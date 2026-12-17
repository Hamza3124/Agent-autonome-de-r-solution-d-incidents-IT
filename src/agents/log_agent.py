"""Agent d'investigation des logs (module 2)."""

from __future__ import annotations

from src.state import IncidentState
from src.utils.log_parser import apache_dirs, linux_dirs, scan_all_logs, summarize_events

MISSING_LOGS = "Fichiers de logs absents : aucun journal Linux ou Apache n'a pu être lu."


def collect_log_findings(state: IncidentState) -> IncidentState:
    """Relit Linux et Apache et remplace ``logs_findings``."""
    if not linux_dirs() and not apache_dirs():
        return IncidentState(logs_findings=[MISSING_LOGS])
    events = scan_all_logs()
    service_events = [
        event
        for event in events
        if event.category
        in {"http_500", "http_503", "apache_error", "oom", "kernel_panic", "alert"}
    ]
    findings = summarize_events(service_events)
    if not findings:
        findings = ["Aucune erreur Linux/Apache (500, 503, OOM, panic, ALERT) sur le périmètre scanné."]
    return IncidentState(logs_findings=findings)
