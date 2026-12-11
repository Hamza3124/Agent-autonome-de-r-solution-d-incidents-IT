"""Démonstration CLI de la boucle d'auto-résolution (module 3)."""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
import uuid
from typing import Any

from langgraph.types import Command

from src.graph import build_graph
from src.state import IncidentState, new_incident
from src.training.train_sla import format_report


DEFAULT_DESCRIPTION = (
    "Le frontal Apache répond par intermittence en erreur, "
    "la CPU d'une instance EC2 reste au-dessus de 85 % "
    "et sshd enregistre une rafale d'échecs d'authentification depuis une IP externe."
)


def _configure(args: argparse.Namespace) -> None:
    os.environ["AIOPS_INGEST_LIMIT"] = str(args.ingest_limit)
    os.environ["AIOPS_EMBEDDINGS"] = args.embeddings
    if args.no_llm:
        os.environ["AIOPS_DISABLE_LLM"] = "1"
    if args.auto_approve:
        os.environ["AIOPS_AUTO_APPROVE"] = "1"
    if args.deny:
        os.environ["AIOPS_DENY"] = "1"
    if args.demo_loop:
        os.environ["AIOPS_DEMO_LOOP"] = "1"
    if args.rebuild_index:
        os.environ["AIOPS_REBUILD_INDEX"] = "1"


def _banner(title: str) -> None:
    line = "─" * 72
    print(f"\n{line}\n{title}\n{line}")


def _bullet(lines: list[str] | None, empty: str) -> None:
    items = list(lines or [])
    if not items:
        print(f"  · {empty}")
        return
    for item in items:
        wrapped = textwrap.fill(item, width=88, subsequent_indent="    ")
        print(f"  · {wrapped}")


def _render_update(update: dict[str, Any]) -> None:
    for node, payload in update.items():
        if not isinstance(payload, dict):
            print(f"[{node}] {payload}")
            continue
        if node == "investigate":
            _banner(f"OBSERVER  ·  investigation {payload.get('iteration_count', '?')}/3")
            print("Logs")
            _bullet(payload.get("logs_findings"), "rien")
            print("Métriques")
            _bullet(payload.get("metrics_findings"), "rien")
            print("Sécurité")
            _bullet(payload.get("security_findings"), "rien")
        elif node == "diagnose":
            _banner("ORIENTER / DÉCIDER  ·  diagnostic")
            print(payload.get("root_cause") or "(cause vide)")
            print(f"Risque : {payload.get('risk_level', '?')}  |  "
                  f"accord humain : {'oui' if payload.get('requires_approval') else 'non'}")
            print("Plan")
            _bullet(payload.get("resolution_plan"), "aucun")
            print("RAG ServiceNow")
            _bullet(payload.get("rag_context"), "aucun cas")
        elif node == "execute_action":
            _banner("AGIR  ·  écriture dans runtime/")
            fresh = payload.get("action_logs") or []
            _bullet(fresh[-6:], "rien")
        elif node == "verify":
            _banner("CONTRÔLER  ·  vérification")
            status = "résolu" if payload.get("is_resolved") else "non résolu"
            print(f"Statut : {status}")
            _bullet((payload.get("action_logs") or [])[-2:], "rien")
        else:
            print(f"[{node}] {payload}")


def _interrupt_payload(snapshot: Any) -> Any:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _ask_human(payload: Any) -> bool:
    print("\n*** Pause humaine (HITL) ***")
    if isinstance(payload, dict):
        print(payload.get("question") or "Approuver le plan ?")
        print(f"Risque : {payload.get('risk_level', '?')}")
        print(payload.get("root_cause") or "")
        for step in payload.get("resolution_plan") or []:
            print(f"  · {step}")
    else:
        print(payload)
    if not sys.stdin.isatty():
        print("Entrée non interactive : approbation automatique.")
        return True
    answer = input("Approuver l'exécution sur ce PC ? [O/n] ").strip().lower()
    return answer in {"", "o", "y", "oui", "yes"}


def run(description: str) -> IncidentState:
    graph = build_graph()
    config = {"configurable": {"thread_id": f"incident-{uuid.uuid4().hex[:8]}"}}
    pending: Any = new_incident(description)
    rebuild = os.environ.get("AIOPS_REBUILD_INDEX") == "1"
    if rebuild:
        from src.rag.vector_store import ingest_incidents

        count = ingest_incidents(rebuild=True)
        print(f"Index reconstruit : {count} incidents.")

    while True:
        for update in graph.stream(pending, config, stream_mode="updates"):
            _render_update(update)
        snapshot = graph.get_state(config)
        payload = _interrupt_payload(snapshot)
        if payload is None:
            values = snapshot.values
            return IncidentState(**values)
        approved = _ask_human(payload)
        pending = Command(resume=approved)


def _final_report(state: IncidentState) -> None:
    _banner("BILAN")
    print(state.get("root_cause") or "(pas de cause)")
    print(f"Risque : {state.get('risk_level', '?')}")
    print(f"Itérations : {state.get('iteration_count', 0)}")
    print("Résolu : " + ("oui" if state.get("is_resolved") else "non — escalade ou plafond de boucle"))
    print("Journal")
    _bullet(state.get("action_logs"), "vide")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Démonstration AIOps multi-agents (boucle OODA, LangGraph)."
    )
    parser.add_argument(
        "--description",
        default=DEFAULT_DESCRIPTION,
        help="Texte de l'incident injecté dans l'état.",
    )
    parser.add_argument("--ingest-limit", type=int, default=400, help="Incidents UCI indexés.")
    parser.add_argument(
        "--embeddings",
        choices=("minilm", "ollama", "hash"),
        default="hash",
        help="minilm = all-MiniLM-L6-v2, ollama = OllamaEmbeddings, hash = hors-ligne.",
    )
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="Force le diagnostic déterministe.")
    parser.add_argument("--auto-approve", action="store_true", help="N'interrompt pas sur risque HIGH.")
    parser.add_argument("--deny", action="store_true", help="Simule un refus humain.")
    parser.add_argument(
        "--demo-loop",
        action="store_true",
        help="Omet la métrique au premier passage pour illustrer la boucle.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure(args)
    _banner("AIOps  ·  auto-résolution d'incidents")
    print(textwrap.fill(args.description, width=88))
    print(
        "Embeddings : "
        + args.embeddings
        + "  |  LLM : "
        + ("désactivé" if args.no_llm else "Ollama qwen2.5:7b si joignable")
    )
    print(format_report())
    final_state = run(args.description)
    _final_report(final_state)
    return 0 if final_state.get("is_resolved") or final_state.get("root_cause") else 1


if __name__ == "__main__":
    raise SystemExit(main())
