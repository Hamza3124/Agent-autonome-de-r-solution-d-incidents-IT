"""Agent d'investigation des métriques système (module 2)."""

from __future__ import annotations

from src.state import IncidentState
from src.utils.metrics_parser import metrics_dir, scan_metrics, summarize_anomalies
from src.utils.paths import data_root

MISSING_METRICS = "Fichiers de métriques absents : aucune série CloudWatch n'a pu être lue."


def _metric_sources_present() -> bool:
    folder = metrics_dir()
    samples = data_root() / "samples" / "memory"
    if folder.exists() and any(folder.glob("*.csv")):
        return True
    return samples.exists() and any(samples.glob("*.csv"))


def collect_metric_findings(state: IncidentState) -> IncidentState:
    """Relit les CSV CloudWatch et remplace ``metrics_findings``."""
    if not _metric_sources_present():
        return IncidentState(metrics_findings=[MISSING_METRICS])
    anomalies = scan_metrics()
    findings = summarize_anomalies(anomalies)
    if not findings:
        findings = ["Aucune série CloudWatch au-dessus du seuil CPU ou en pic statistique."]
    return IncidentState(metrics_findings=findings)
