"""Agent d'exécution et pause humaine (module 3).

Après accord, chaque étape du plan est écrite dans ``runtime/`` sur ce PC.
``systemctl`` et ``iptables`` ne sont pas lancés. La vérification relit
les fichiers produits.

Si ``requires_approval`` est vrai, le nœud appelle ``interrupt`` (HITL
LangGraph) sauf ``AIOPS_AUTO_APPROVE=1`` ou une entrée standard non interactive.
"""

from __future__ import annotations

import os
import sys

from src.agents.remediation import apply_step
from src.state import IncidentState


def _approved(state: IncidentState) -> bool:
    if os.environ.get("AIOPS_AUTO_APPROVE") == "1":
        return True
    if os.environ.get("AIOPS_DENY") == "1":
        return False
    from langgraph.types import interrupt

    decision = interrupt(
        {
            "question": "Approuver l'exécution du plan de remédiation ?",
            "risk_level": state.get("risk_level", "LOW"),
            "root_cause": state.get("root_cause", ""),
            "resolution_plan": list(state.get("resolution_plan") or []),
        }
    )
    if isinstance(decision, dict):
        return bool(decision.get("approved", decision.get("approve", False)))
    return bool(decision)


def execute_action(state: IncidentState) -> IncidentState:
    """Écrit le plan dans ``runtime/``. Suspend le graphe si le risque exige un accord."""
    plan = list(state.get("resolution_plan") or [])
    logs = list(state.get("action_logs") or [])
    if not plan:
        logs.append("SKIP aucune action dans le plan.")
        return IncidentState(action_logs=logs)

    if state.get("requires_approval"):
        if not sys.stdin.isatty() and os.environ.get("AIOPS_AUTO_APPROVE") != "1":
            if os.environ.get("AIOPS_DENY") != "1" and os.environ.get("AIOPS_FORCE_HITL") != "1":
                os.environ["AIOPS_AUTO_APPROVE"] = "1"
        allowed = _approved(state)
        if not allowed:
            logs.append("REJECT Plan refusé par l'opérateur. Aucun fichier écrit.")
            return IncidentState(action_logs=logs)
        logs.append(
            f"APPROVE Plan accepté (risque {state.get('risk_level', 'LOW')})."
        )

    for step in plan:
        logs.append(apply_step(step, state))
    return IncidentState(action_logs=logs)
