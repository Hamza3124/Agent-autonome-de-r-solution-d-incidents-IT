"""Agent de contrôle après action (module 3).

La vérification relit les fichiers écrits dans ``runtime/`` : Apache actif,
adresse présente dans la blocklist, maximum du CSV CPU inférieur ou égal
à 85 %. Les archives publiques ne sont pas modifiées.
Un refus opérateur fige ``iteration_count`` à 3 pour sortir de la boucle
et laisser la main à un humain.
"""

from __future__ import annotations

from src.agents.reasoning_agent import _needs_logs, _needs_metrics, _needs_security
from src.agents.remediation import logs_applied, metrics_applied, security_applied
from src.state import IncidentState

_MAX_ITERATIONS = 3


def verify(state: IncidentState) -> IncidentState:
    """Déclare l'incident résolu si chaque fichier de remédiation est en place."""
    logs = list(state.get("action_logs") or [])
    if any(line.startswith("REJECT") for line in logs):
        logs.append("Escalade humaine : l'opérateur a refusé le plan.")
        return IncidentState(action_logs=logs, is_resolved=False, iteration_count=_MAX_ITERATIONS)

    missing: list[str] = []
    if _needs_logs(state) and not logs_applied():
        missing.append("logs")
    if _needs_security(state) and not security_applied(state):
        missing.append("sécurité")
    if _needs_metrics(state) and not metrics_applied():
        missing.append("métriques")

    if missing:
        logs.append(
            "VERIFY échec : preuves encore ouvertes (" + ", ".join(missing) + ")."
        )
        return IncidentState(action_logs=logs, is_resolved=False)

    logs.append("VERIFY retour nominal : les fichiers de runtime/ confirment la remédiation.")
    return IncidentState(action_logs=logs, is_resolved=True)
