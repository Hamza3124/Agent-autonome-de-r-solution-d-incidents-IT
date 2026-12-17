"""Agent d'investigation sécurité (module 2).

Repère les échecs d'authentification et les adresses sources répétées.
Les actions proposées plus tard sont défensives (blocage simulé), jamais
des procédures d'intrusion.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from src.state import IncidentState
from src.utils.log_parser import category_label, linux_dirs, scan_linux_logs

MISSING_SECURITY = "Fichiers de logs absents : les échecs SSH n'ont pas pu être lus."

_HOST = re.compile(r"rhost=([^\s]+)", re.IGNORECASE)
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_BRUTE_FORCE_MIN = 5


def collect_security_findings(state: IncidentState) -> IncidentState:
    """Agrège Failed password / authentication failure et les IP dominantes."""
    if not linux_dirs():
        return IncidentState(security_findings=[MISSING_SECURITY])
    events = [
        event
        for event in scan_linux_logs()
        if event.category in {"failed_password", "auth_failure"}
    ]
    if not events:
        return IncidentState(
            security_findings=["Aucun échec d'authentification dans les logs Linux scannés."]
        )

    hosts: Counter[str] = Counter()
    for event in events:
        match = _HOST.search(event.line)
        if not match:
            ip_match = _IPV4.search(event.line)
            token = ip_match.group(0) if ip_match else ""
        else:
            token = match.group(1).strip()
        if token and token not in {"?", "-"}:
            hosts[token] += 1

    findings: list[str] = []
    by_category: Counter[str] = Counter(event.category for event in events)
    for category, count in by_category.items():
        sample = next(event for event in events if event.category == category)
        findings.append(
            f"{category_label(category)} : {count} occurrence(s), "
            f"exemple {Path(sample.path).name}:{sample.line_number}"
        )

    if hosts:
        top_host, top_count = hosts.most_common(1)[0]
        if top_count >= _BRUTE_FORCE_MIN:
            findings.append(
                f"Brute force probable depuis {top_host} : {top_count} échecs "
                f"(seuil {_BRUTE_FORCE_MIN})."
            )
        else:
            findings.append(f"Source la plus fréquente : {top_host} ({top_count} échecs).")
        others = ", ".join(f"{host} ({count})" for host, count in hosts.most_common(3))
        findings.append(f"Top sources : {others}.")
    return IncidentState(security_findings=findings)
