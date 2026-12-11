"""Agent d'investigation des métriques système (module 2)."""

from __future__ import annotations

from src.state import IncidentState
from src.utils.metrics_parser import scan_metrics, summarize_anomalies


def collect_metric_findings(state: IncidentState) -> IncidentState:
    """Relit les CSV CloudWatch et remplace ``metrics_findings``."""
    anomalies = scan_metrics()
    findings = summarize_anomalies(anomalies)
    if not findings:
        findings = ["Aucune série CloudWatch au-dessus du seuil CPU ou en pic statistique."]
    return IncidentState(metrics_findings=findings)
