"""Analyse des métriques CloudWatch / NAB (module 1).

Les CSV ``realAWSCloudwatch`` ont deux colonnes : ``timestamp,value``.
Le seuil CPU de 85 % ne s'applique qu'aux fichiers dont le nom contient
``cpu``. Les autres séries (réseau, disque, ASG) sont jugées sur un pic
statistique (moyenne + 3 écarts-types). Une fuite mémoire est signalée
quand le nom évoque la RAM et que la fin de série dépasse nettement le début.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

from src.utils.paths import data_root, resolve_dataset_dir

CPU_THRESHOLD = 85.0


@dataclass(frozen=True)
class MetricAnomaly:
    """Un écart retenu sur une série temporelle."""

    path: str
    metric: str
    kind: str
    timestamp: str
    value: float
    detail: str


def metrics_dir() -> Path:
    return resolve_dataset_dir("realAWSCloudwatch")


def _metric_family(path: Path) -> str:
    name = path.stem.lower()
    if "cpu" in name:
        return "cpu"
    if any(token in name for token in ("mem", "memory", "ram")):
        return "memory"
    if "disk" in name:
        return "disk"
    if "network" in name or name.endswith("_networkin"):
        return "network"
    return "other"


def _slope(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    x_mean = (count - 1) / 2
    y_mean = sum(values) / count
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values))
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _load_series(path: Path) -> list[tuple[str, float]]:
    points: list[tuple[str, float]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return points
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        time_key = fields.get("timestamp") or fields.get("time")
        value_key = fields.get("value")
        if time_key is None or value_key is None:
            return points
        for row in reader:
            raw_value = (row.get(value_key) or "").strip()
            raw_time = (row.get(time_key) or "").strip()
            if not raw_value:
                continue
            try:
                points.append((raw_time, float(raw_value)))
            except ValueError:
                continue
    return points


def analyze_series(path: Path, cpu_threshold: float = CPU_THRESHOLD) -> list[MetricAnomaly]:
    """Détecte seuil CPU, pic statistique ou dérive type fuite mémoire."""
    try:
        points = _load_series(path)
    except OSError:
        return []
    if len(points) < 5:
        return []

    family = _metric_family(path)
    values = [value for _, value in points]
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    peak_index = max(range(len(values)), key=values.__getitem__)
    peak_time, peak_value = points[peak_index]
    anomalies: list[MetricAnomaly] = []

    if family == "cpu":
        hot = [(ts, value) for ts, value in points if value > cpu_threshold]
        if hot:
            anomalies.append(
                MetricAnomaly(
                    path=str(path),
                    metric="cpu",
                    kind="threshold",
                    timestamp=peak_time,
                    value=peak_value,
                    detail=(
                        f"CPU critique dans {path.name} : max {peak_value:.1f}% "
                        f"à {peak_time}, {len(hot)} point(s) au-dessus de {cpu_threshold:.0f}%"
                    ),
                )
            )

    if family == "memory":
        head = values[: max(1, len(values) // 5)]
        tail = values[-max(1, len(values) // 5) :]
        head_mean = statistics.fmean(head)
        tail_mean = statistics.fmean(tail)
        if head_mean > 0 and tail_mean > head_mean * 1.25 and _slope(values) > 0:
            anomalies.append(
                MetricAnomaly(
                    path=str(path),
                    metric="memory",
                    kind="memory_leak",
                    timestamp=points[-1][0],
                    value=tail_mean,
                    detail=(
                        f"Dérive mémoire dans {path.name} : moyenne initiale "
                        f"{head_mean:.1f} → fin de série {tail_mean:.1f}"
                    ),
                )
            )

    if family != "cpu":
        fence = mean + 3 * stdev
        if stdev > 0 and peak_value > fence and peak_value > mean * 1.5:
            anomalies.append(
                MetricAnomaly(
                    path=str(path),
                    metric=family,
                    kind="spike",
                    timestamp=peak_time,
                    value=peak_value,
                    detail=(
                        f"Pic {family} dans {path.name} : max {peak_value:.1f} "
                        f"(moyenne {mean:.1f}) à {peak_time}"
                    ),
                )
            )
    return anomalies


def scan_metrics(
    directory: Path | None = None,
    cpu_threshold: float = CPU_THRESHOLD,
) -> list[MetricAnomaly]:
    """Parcourt tous les CSV du dossier CloudWatch."""
    if directory is not None:
        roots = [directory]
    else:
        roots = [metrics_dir(), data_root() / "samples" / "memory"]
    anomalies: list[MetricAnomaly] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.csv")):
            anomalies.extend(analyze_series(path, cpu_threshold=cpu_threshold))
    return anomalies


def summarize_anomalies(anomalies: list[MetricAnomaly], limit: int = 8) -> list[str]:
    """Priorise les dépassements CPU, puis les fuites, puis les pics."""
    rank = {"threshold": 0, "memory_leak": 1, "spike": 2}
    ordered = sorted(anomalies, key=lambda item: (rank.get(item.kind, 9), -item.value))
    return [item.detail for item in ordered[:limit]]
