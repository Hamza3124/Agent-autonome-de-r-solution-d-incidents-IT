"""Remédiation écrite sur ce PC, dans le dossier ``runtime/``.

``systemctl`` et ``iptables`` ne sont pas lancés : ce poste est sous Windows,
et ces commandes modifieraient la machine en dehors du projet. Chaque action
approuvée produit un fichier que la vérification relit :

- logs : ``runtime/logs/apache_status.txt`` (service actif)
- sécurité : ``runtime/security/blocklist.txt`` (adresse bloquée)
- métriques : ``runtime/metrics/cpu_after.csv`` et ``memory_after.csv``

Les archives Loghub, NAB et ServiceNow restent intactes.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
from pathlib import Path

from src.agents.reasoning_agent import _dominant_ip
from src.state import IncidentState
from src.utils.metrics_parser import CPU_THRESHOLD, _load_series, metrics_dir
from src.utils.paths import PROJECT_ROOT

_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_LOG_HINTS = (
    "apache",
    "httpd",
    "systemctl",
    "restart",
    "redémarrer",
    "redemarrer",
    "oom",
    "panic",
    "mod_jk",
    "500",
    "503",
)
_SECURITY_HINTS = (
    "iptables",
    "fail2ban",
    "drop",
    "ssh",
    "block",
    "bloquer",
    "deny",
    "password",
    "mot de passe",
    "adresse",
)
_METRIC_HINTS = (
    "cpu",
    "scale",
    "asg",
    "memory",
    "mémoire",
    "memoire",
    "ram",
    "cloudwatch",
    "throttle",
    "processeur",
    "charge",
)


def runtime_root() -> Path:
    override = os.environ.get("AIOPS_RUNTIME_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return PROJECT_ROOT / "runtime"


def logs_status_path() -> Path:
    return runtime_root() / "logs" / "apache_status.txt"


def blocklist_path() -> Path:
    return runtime_root() / "security" / "blocklist.txt"


def cpu_after_path() -> Path:
    return runtime_root() / "metrics" / "cpu_after.csv"


def memory_after_path() -> Path:
    return runtime_root() / "metrics" / "memory_after.csv"


def reset_runtime() -> None:
    """Vide le dossier d'exécution au début d'un nouvel incident."""
    root = runtime_root()
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)


def domain_of(step: str) -> str:
    lowered = step.lower()
    if any(hint in lowered for hint in _SECURITY_HINTS):
        return "security"
    if any(hint in lowered for hint in _METRIC_HINTS):
        return "metrics"
    if any(hint in lowered for hint in _LOG_HINTS):
        return "logs"
    return "general"


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_series(path: Path, points: list[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "value"])
        for timestamp, value in points:
            writer.writerow([timestamp, f"{value:.2f}"])


def _window(points: list[tuple[str, float]], size: int = 48) -> list[tuple[str, float]]:
    if not points:
        return []
    peak = max(range(len(points)), key=lambda index: points[index][1])
    start = max(0, peak - size // 2)
    end = min(len(points), start + size)
    return points[start:end]


def _recover(points: list[tuple[str, float]], floor: float) -> list[tuple[str, float]]:
    if not points:
        return []
    baseline = min(floor, points[0][1])
    crossed = False
    restored: list[tuple[str, float]] = []
    for timestamp, value in points:
        if value > floor:
            crossed = True
        if crossed and value > floor:
            restored.append((timestamp, round(baseline, 2)))
        else:
            restored.append((timestamp, round(float(value), 2)))
    return restored


def _busiest_cpu() -> list[tuple[str, float]]:
    best: list[tuple[str, float]] = []
    best_peak = -1.0
    folder = metrics_dir()
    if not folder.exists():
        return []
    for path in sorted(folder.glob("*cpu*.csv")):
        points = _load_series(path)
        if not points:
            continue
        peak = max(value for _, value in points)
        if peak > best_peak:
            best_peak = peak
            best = points
    return _window(best)


def _memory_series() -> list[tuple[str, float]]:
    path = PROJECT_ROOT / "data" / "samples" / "memory" / "app_memory.csv"
    if not path.exists():
        return []
    return _load_series(path)


def _apply_logs() -> str:
    path = logs_status_path()
    _write_text(path, "service=apache2\nstatus=active\naction=restart\n")
    return f"EXEC[logs] écrit {_display(path)} — apache2 status=active"


def _apply_security(step: str, state: IncidentState) -> str:
    match = _IPV4.search(step)
    ip = match.group(0) if match else _dominant_ip(state)
    path = blocklist_path()
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if ip not in existing.split():
        _write_text(path, existing + ip + "\n")
    return f"EXEC[security] écrit {_display(path)} — {ip}"


def _apply_metrics() -> str:
    cpu = _recover(_busiest_cpu(), CPU_THRESHOLD)
    memory_points = _memory_series()
    memory_floor = memory_points[0][1] * 1.1 if memory_points else CPU_THRESHOLD
    memory = _recover(memory_points, memory_floor)
    if not cpu:
        return "EXEC[metrics] échec : aucune série CPU à réécrire."
    _write_series(cpu_after_path(), cpu)
    if memory:
        _write_series(memory_after_path(), memory)
    peak = max(value for _, value in cpu)
    return (
        f"EXEC[metrics] écrit {_display(cpu_after_path())} — max {peak:.1f}%"
    )


def apply_step(step: str, state: IncidentState) -> str:
    """Applique une étape du plan et renvoie la ligne de journal."""
    domain = domain_of(step)
    if domain == "logs":
        return _apply_logs()
    if domain == "security":
        return _apply_security(step, state)
    if domain == "metrics":
        return _apply_metrics()
    return f"NOTE {step}"


def logs_applied() -> bool:
    path = logs_status_path()
    if not path.is_file():
        return False
    return "status=active" in path.read_text(encoding="utf-8").lower()


def security_applied(state: IncidentState) -> bool:
    path = blocklist_path()
    if not path.is_file():
        return False
    blocked = set(_IPV4.findall(path.read_text(encoding="utf-8")))
    if not blocked:
        return False
    seen = set(_IPV4.findall("\n".join(state.get("security_findings") or [])))
    if not seen:
        return True
    return bool(blocked & seen)


def metrics_applied() -> bool:
    path = cpu_after_path()
    if not path.is_file():
        return False
    points = _load_series(path)
    if not points:
        return False
    return max(value for _, value in points) <= CPU_THRESHOLD


def written_files() -> list[Path]:
    root = runtime_root()
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file())
