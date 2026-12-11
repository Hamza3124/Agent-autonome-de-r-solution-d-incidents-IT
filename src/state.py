"""État partagé du graphe d'incident (module 2).

Toutes les clés sont optionnelles au sens TypedDict (``total=False``) pour
que chaque nœud LangGraph ne renvoie que les champs qu'il met à jour.
LangGraph écrase la valeur précédente de chaque clé renvoyée.
"""

from __future__ import annotations

from typing import TypedDict


class IncidentState(TypedDict, total=False):
    """Mémoire unique de la boucle OODA.

    Attributes:
        incident_description: Signalement libre (ticket, alerte, phrase opérateur).
        logs_findings: Preuves extraites des logs Linux et Apache.
        metrics_findings: Preuves extraites des séries CloudWatch.
        security_findings: Preuves d'authentification échouée, brute force, IP.
        rag_context: Incidents ServiceNow similaires (symptôme + code de clôture).
        root_cause: Cause racine retenue par l'agent de diagnostic.
        resolution_plan: Actions ordonnées, écrites dans ``runtime/`` après accord.
        risk_level: ``LOW``, ``MEDIUM`` ou ``HIGH``.
        requires_approval: Vrai si un humain doit valider avant exécution.
        action_logs: Journal des commandes simulées, refus et escalades.
        is_resolved: Vrai quand la vérification juge l'incident traité.
        iteration_count: Nombre de passages dans ``investigate`` (plafond 3).
    """

    incident_description: str
    logs_findings: list[str]
    metrics_findings: list[str]
    security_findings: list[str]
    rag_context: list[str]
    root_cause: str
    resolution_plan: list[str]
    risk_level: str
    requires_approval: bool
    action_logs: list[str]
    is_resolved: bool
    iteration_count: int


def new_incident(description: str) -> IncidentState:
    """État initial d'un incident, avant la première observation."""
    return IncidentState(
        incident_description=description.strip(),
        logs_findings=[],
        metrics_findings=[],
        security_findings=[],
        rag_context=[],
        root_cause="",
        resolution_plan=[],
        risk_level="LOW",
        requires_approval=False,
        action_logs=[],
        is_resolved=False,
        iteration_count=0,
    )
