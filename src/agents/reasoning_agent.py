"""Agent de diagnostic LLM + RAG (module 2).

Utilise ``ChatOllama(model='qwen2.5:7b', temperature=0.1)`` et une sortie
Pydantic. Si Ollama n'est pas joignable, un diagnostic déterministe reprend
les mêmes champs pour que la démo reste exécutable.
"""

from __future__ import annotations

import os
import re
import socket
from typing import Literal

from pydantic import BaseModel, Field

from src.rag.vector_store import query_similar_incidents
from src.state import IncidentState

_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


class Diagnosis(BaseModel):
    """Décision structurée produite par le modèle ou le repli local."""

    root_cause: str = Field(
        description=(
            "Deux phrases courtes, en français simple. "
            "La première dit ce qui ne va pas. La seconde donne la preuve "
            "(un chiffre ou une erreur vue). Pas d'anglais et pas de commande."
        )
    )
    resolution_plan: list[str] = Field(
        description=(
            "Une phrase française par action, à l'infinitif. "
            "Choisir seulement les phrases utiles parmi : "
            "redémarrer Apache, bloquer l'adresse, baisser la charge du processeur, "
            "surveiller encore cinq minutes."
        )
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="LOW, MEDIUM ou HIGH selon l'impact production et sécurité."
    )
    requires_approval: bool = Field(
        description="True si un opérateur doit valider avant toute action à risque."
    )


def _ollama_base() -> str:
    return os.environ.get("AIOPS_OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def _ollama_reachable(timeout: float = 0.4) -> bool:
    from urllib.parse import urlparse

    parsed = urlparse(_ollama_base())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _already(state: IncidentState, tag: str) -> bool:
    blob = " ".join(state.get("action_logs") or []).lower()
    return tag in blob


def _dominant_ip(state: IncidentState) -> str:
    for line in state.get("security_findings") or []:
        match = _IPV4.search(line)
        if match:
            return match.group(0)
    return "218.188.2.4"


def _missing_only(findings: list[str]) -> bool:
    return bool(findings) and all("absents" in line.lower() for line in findings)


def _needs_logs(state: IncidentState) -> bool:
    findings = state.get("logs_findings") or []
    if not findings or _missing_only(findings):
        return False
    blob = " ".join(findings).lower()
    return "aucune erreur" not in blob


def _needs_metrics(state: IncidentState) -> bool:
    findings = state.get("metrics_findings") or []
    if not findings or _missing_only(findings):
        return False
    blob = " ".join(findings).lower()
    return "aucune série" not in blob


def _needs_security(state: IncidentState) -> bool:
    findings = state.get("security_findings") or []
    if not findings or _missing_only(findings):
        return False
    blob = " ".join(findings).lower()
    return "aucun échec" not in blob


def fallback_diagnosis(state: IncidentState) -> Diagnosis:
    """Décision locale alignée sur les preuves déjà collectées."""
    logs = _needs_logs(state)
    metrics = _needs_metrics(state)
    security = _needs_security(state)
    if os.environ.get("AIOPS_DEMO_LOOP") == "1" and int(state.get("iteration_count") or 0) <= 1:
        metrics = False

    plan: list[str] = []
    if logs and not _already(state, "exec[logs]"):
        plan.append(_LOG_STEP)
    if security and not _already(state, "exec[security]"):
        plan.append(_security_step(state))
    if metrics and not _already(state, "exec[metrics]"):
        plan.append(_METRIC_STEP)
    if not plan:
        plan.append(_WATCH_STEP)

    if not (logs or metrics or security):
        cause = "Rien d'anormal dans les journaux, la sécurité ou les courbes."
        level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    elif security and (logs or metrics):
        cause = (
            f"Plusieurs problèmes arrivent ensemble. "
            f"L'adresse {_dominant_ip(state)} envoie trop de mots de passe refusés, "
            "et la machine ou le site web montre aussi une panne."
        )
        level = "HIGH"
    elif security:
        cause = (
            f"Quelqu'un force l'entrée. "
            f"L'adresse {_dominant_ip(state)} envoie beaucoup de mots de passe refusés."
        )
        level = "HIGH"
    elif logs and metrics:
        cause = (
            "Le serveur web n'arrive plus à répondre correctement. "
            "Le processeur dépasse 85 % et Apache renvoie des erreurs 500 et 503."
        )
        level = "MEDIUM"
    elif logs:
        cause = (
            "Le site web renvoie des erreurs. "
            "Apache signale des pages 500 ou 503, ou la machine manque de mémoire."
        )
        level = "MEDIUM"
    else:
        cause = (
            "La machine est trop chargée. "
            "Le processeur dépasse 85 %, ou la mémoire monte sans redescendre."
        )
        level = "MEDIUM"

    return Diagnosis(
        root_cause=cause,
        resolution_plan=plan,
        risk_level=level,
        requires_approval=level == "HIGH",
    )


def _prompt(state: IncidentState) -> str:
    def block(title: str, lines: list[str]) -> str:
        body = "\n".join(f"- {line}" for line in lines) or "- (vide)"
        return f"{title}\n{body}"

    return (
        "Tu es l'agent de diagnostic. "
        "Écris en français facile, avec des phrases courtes. "
        "Pas d'anglais, pas de commande, pas de sigle sans le dire en clair. "
        "N'invente pas une preuve qui n'est pas dans les listes. "
        "La cause tient en deux phrases : ce qui ne va pas, puis la preuve. "
        "Le plan ne contient que les phrases utiles, une par ligne : "
        "« Redémarrer Apache pour effacer les erreurs 500 et 503. » "
        "« Bloquer l'adresse <ip>, qui envoie trop de mauvais mots de passe. » "
        "« Baisser la charge du processeur au-dessous de 85 %. » "
        "S'il n'y a plus rien à faire : "
        "« Surveiller encore cinq minutes, sans rien changer. » "
        "requires_approval est true seulement si le risque est HIGH "
        "(attaque par mot de passe, ou panne grave du site).\n\n"
        f"Incident : {state.get('incident_description', '')}\n"
        f"Itération : {state.get('iteration_count', 0)}\n\n"
        + block("Logs", list(state.get("logs_findings") or []))
        + "\n"
        + block("Métriques", list(state.get("metrics_findings") or []))
        + "\n"
        + block("Sécurité", list(state.get("security_findings") or []))
        + "\n"
        + block("Incidents similaires", list(state.get("rag_context") or []))
        + "\n"
        + block("Actions déjà tentées", list(state.get("action_logs") or []))
    )


_LOG_STEP = "Redémarrer Apache pour effacer les erreurs 500 et 503."
_METRIC_STEP = "Baisser la charge du processeur au-dessous de 85 %."
_WATCH_STEP = "Surveiller encore cinq minutes, sans rien changer."


def _security_step(state: IncidentState) -> str:
    return (
        f"Bloquer l'adresse {_dominant_ip(state)}, "
        "qui envoie trop de mauvais mots de passe."
    )


def _ensure_plan(state: IncidentState, plan: list[str]) -> list[str]:
    """Ajoute l'action manquante pour chaque preuve encore ouverte.

    Le modèle rédige la cause. S'il oublie la phrase qui écrit le fichier
    correspondant, la vérification resterait sur « non ». La saturation
    CPU / mémoire n'a que cette action : elle doit toujours être dans le plan.
    """
    from src.agents.remediation import domain_of

    steps = [step.strip() for step in plan if step and step.strip()]
    covered = {domain_of(step) for step in steps}
    skip_metrics = (
        os.environ.get("AIOPS_DEMO_LOOP") == "1"
        and int(state.get("iteration_count") or 0) <= 1
    )
    if _needs_logs(state) and "logs" not in covered and not _already(state, "exec[logs]"):
        steps.append(_LOG_STEP)
    if _needs_security(state) and "security" not in covered and not _already(state, "exec[security]"):
        steps.append(_security_step(state))
    if (
        not skip_metrics
        and _needs_metrics(state)
        and "metrics" not in covered
        and not _already(state, "exec[metrics]")
    ):
        steps.append(_METRIC_STEP)
    actionable = [step for step in steps if domain_of(step) != "general"]
    if actionable:
        return actionable
    return steps or [_WATCH_STEP]


def _plain_step(step: str) -> str:
    """Traduit les anciennes commandes en une phrase française."""
    text = step.strip()
    lowered = text.lower()
    if "systemctl" in lowered and "apache" in lowered:
        return "Redémarrer Apache pour effacer les erreurs 500 et 503."
    if "iptables" in lowered or "fail2ban" in lowered:
        match = _IPV4.search(text)
        address = match.group(0) if match else _dominant_ip({})
        return f"Bloquer l'adresse {address}, qui envoie trop de mauvais mots de passe."
    if "scale out" in lowered or "asg" in lowered:
        return "Baisser la charge du processeur au-dessous de 85 %."
    return text


def _llm_diagnosis(state: IncidentState) -> Diagnosis:
    from langchain_ollama import ChatOllama

    model_name = os.environ.get("AIOPS_LLM_MODEL", "qwen2.5:7b")
    llm = ChatOllama(model=model_name, temperature=0.1, base_url=_ollama_base())
    structured = llm.with_structured_output(Diagnosis)
    result = structured.invoke(_prompt(state))
    if isinstance(result, Diagnosis):
        return result
    return Diagnosis.model_validate(result)


def diagnose(state: IncidentState) -> IncidentState:
    """Consulte le RAG puis produit cause, plan, risque et besoin d'accord."""
    query = " ".join(
        [
            state.get("incident_description") or "",
            " ".join(state.get("logs_findings") or []),
            " ".join(state.get("metrics_findings") or []),
            " ".join(state.get("security_findings") or []),
        ]
    ).strip()
    try:
        rag_context = query_similar_incidents(query, k=3)
    except Exception as exc:
        rag_context = [f"RAG indisponible ({exc.__class__.__name__}: {exc})."]

    enriched = IncidentState(**state)
    enriched["rag_context"] = rag_context

    use_llm = os.environ.get("AIOPS_DISABLE_LLM") != "1" and _ollama_reachable()
    source = "qwen2.5:7b"
    if use_llm:
        try:
            decision = _llm_diagnosis(enriched)
        except Exception as exc:
            decision = fallback_diagnosis(enriched)
            source = f"repli local ({exc.__class__.__name__})"
    else:
        decision = fallback_diagnosis(enriched)
        source = "repli local (Ollama injoignable ou AIOPS_DISABLE_LLM=1)"

    note = f"DIAG source={source} risk={decision.risk_level}"
    plan = _ensure_plan(enriched, [_plain_step(step) for step in decision.resolution_plan])
    return IncidentState(
        rag_context=rag_context,
        root_cause=decision.root_cause.strip(),
        resolution_plan=plan,
        risk_level=decision.risk_level,
        requires_approval=bool(decision.requires_approval),
        action_logs=list(state.get("action_logs") or []) + [note],
    )
