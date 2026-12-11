"""Orchestration LangGraph de la boucle OODA (module 3).

Nœuds : ``investigate`` → ``diagnose`` → ``execute_action`` → ``verify``.
Après vérification, retour vers ``investigate`` tant que l'incident n'est
pas résolu et que ``iteration_count`` est strictement inférieur à 3.
"""

from __future__ import annotations

import os
from typing import Literal

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # versions plus anciennes du package
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from src.agents.action_agent import execute_action
from src.agents.log_agent import collect_log_findings
from src.agents.reasoning_agent import diagnose
from src.agents.security_agent import collect_security_findings
from src.agents.system_agent import collect_metric_findings
from src.agents.verification_agent import verify
from src.state import IncidentState

MAX_ITERATIONS = 3

_NO_LOGS = [
    "Aucune erreur Linux/Apache (500, 503, OOM, panic, ALERT) sur le périmètre scanné."
]
_NO_METRICS = [
    "Aucune série CloudWatch au-dessus du seuil CPU ou en pic statistique."
]
_NO_SECURITY = [
    "Aucun échec d'authentification dans les logs Linux scannés."
]


def _emit(event: dict) -> None:
    """Envoie un événement d'interface. Sans stream custom, l'appel est ignoré."""
    try:
        writer = get_stream_writer()
    except Exception:
        return
    if not callable(writer):
        return
    try:
        writer(event)
    except Exception:
        return


def apply_scenario(
    logs: list[str],
    metrics: list[str],
    security: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Filtre les preuves selon ``AIOPS_SCENARIO`` (web, ssh, saturation, all)."""
    scenario = os.environ.get("AIOPS_SCENARIO", "all").strip().lower()
    if scenario in {"", "all"}:
        return logs, metrics, security
    if scenario == "web":
        return logs, metrics, list(_NO_SECURITY)
    if scenario == "ssh":
        return list(_NO_LOGS), list(_NO_METRICS), security
    if scenario == "saturation":
        return list(_NO_LOGS), metrics, list(_NO_SECURITY)
    return logs, metrics, security


def investigate(state: IncidentState) -> IncidentState:
    """Observe : logs, métriques et sécurité, et avance le compteur."""
    count = int(state.get("iteration_count") or 0) + 1
    if count == 1:
        from src.agents.remediation import reset_runtime

        reset_runtime()
    _emit({"agent": "logs", "status": "running", "iteration": count})
    raw_logs = list(collect_log_findings(state).get("logs_findings") or [])
    log_findings, _, _ = apply_scenario(raw_logs, [], [])
    _emit({"agent": "logs", "status": "done", "detail": log_findings[:4], "iteration": count})

    _emit({"agent": "system", "status": "running", "iteration": count})
    raw_metrics = list(collect_metric_findings(state).get("metrics_findings") or [])
    _, metric_findings, _ = apply_scenario([], raw_metrics, [])
    _emit({"agent": "system", "status": "done", "detail": metric_findings[:4], "iteration": count})

    _emit({"agent": "security", "status": "running", "iteration": count})
    raw_security = list(collect_security_findings(state).get("security_findings") or [])
    _, _, security_findings = apply_scenario([], [], raw_security)
    _emit({"agent": "security", "status": "done", "detail": security_findings[:4], "iteration": count})
    return IncidentState(
        iteration_count=count,
        logs_findings=log_findings,
        metrics_findings=metric_findings,
        security_findings=security_findings,
    )


def diagnose_node(state: IncidentState) -> IncidentState:
    _emit({"agent": "reasoning", "status": "running"})
    result = diagnose(state)
    _emit(
        {
            "agent": "reasoning",
            "status": "done",
            "detail": [result.get("root_cause") or ""],
            "risk_level": result.get("risk_level", ""),
            "requires_approval": bool(result.get("requires_approval")),
        }
    )
    return result


def execute_node(state: IncidentState) -> IncidentState:
    _emit({"agent": "action", "status": "running"})
    result = execute_action(state)
    lines = list(result.get("action_logs") or [])
    rejected = any(line.startswith("REJECT") for line in lines)
    _emit(
        {
            "agent": "action",
            "status": "rejected" if rejected else "done",
            "detail": lines[-4:],
        }
    )
    return result


def verify_node(state: IncidentState) -> IncidentState:
    _emit({"agent": "verification", "status": "running"})
    result = verify(state)
    resolved = bool(result.get("is_resolved"))
    _emit(
        {
            "agent": "verification",
            "status": "done" if resolved else "failed",
            "detail": list(result.get("action_logs") or [])[-2:],
        }
    )
    return result


def route_after_verify(state: IncidentState) -> Literal["investigate", "__end__"]:
    """Boucle OODA ou clôture."""
    if state.get("is_resolved"):
        return END
    if int(state.get("iteration_count") or 0) >= MAX_ITERATIONS:
        return END
    return "investigate"


def build_graph():
    """Compile le graphe avec un checkpointer mémoire (nécessaire au HITL)."""
    builder = StateGraph(IncidentState)
    builder.add_node("investigate", investigate)
    builder.add_node("diagnose", diagnose_node)
    builder.add_node("execute_action", execute_node)
    builder.add_node("verify", verify_node)
    builder.add_edge(START, "investigate")
    builder.add_edge("investigate", "diagnose")
    builder.add_edge("diagnose", "execute_action")
    builder.add_edge("execute_action", "verify")
    builder.add_conditional_edges("verify", route_after_verify)
    return builder.compile(checkpointer=InMemorySaver())
