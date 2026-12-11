"""Dashboard Streamlit du monitor d'incidents (module 3).

Lance les six agents via le graphe LangGraph, suspend l'exécution quand
``requires_approval`` est vrai, puis compare le CPU et la RAM avant et
après les fichiers écrits dans ``runtime/``.

    streamlit run app.py
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from langgraph.types import Command

from src.agents.remediation import cpu_after_path, memory_after_path, written_files
from src.training.train_sla import format_report, load_report
from src.graph import build_graph
from src.state import new_incident
from src.utils.metrics_parser import metrics_dir
from src.utils.paths import PROJECT_ROOT

AGENTS: tuple[tuple[str, str, str, str], ...] = (
    ("logs", "Agent logs", "Investigation", ":material/description:"),
    ("system", "Agent système", "Investigation", ":material/speed:"),
    ("security", "Agent sécurité", "Investigation", ":material/shield:"),
    ("reasoning", "Agent diagnostic", "Diagnostic", ":material/psychology:"),
    ("action", "Agent action", "Action", ":material/build:"),
    ("verification", "Agent vérification", "Vérifié", ":material/fact_check:"),
)

SCENARIOS: dict[str, dict[str, str]] = {
    "web": {
        "label": "Serveur Web Lent",
        "description": (
            "Le frontal Apache répond lentement : erreurs HTTP 500/503, "
            "workers mod_jk en erreur et CPU d'instance au-dessus de 85 %."
        ),
    },
    "ssh": {
        "label": "Attaque SSH Force Brute",
        "description": (
            "sshd enregistre une rafale d'échecs d'authentification "
            "et des Failed password depuis une adresse externe."
        ),
    },
    "saturation": {
        "label": "Saturation CPU / mémoire",
        "description": (
            "Une instance EC2 reste au-dessus de 85 % de CPU "
            "et la mémoire dérive comme lors d'une fuite."
        ),
    },
    "all": {
        "label": "Incident combiné",
        "description": (
            "Apache en erreur, CPU saturée et brute force SSH au même moment."
        ),
    },
}

_STATUS_BADGE = {
    "pending": ("En attente", "gray", ":material/schedule:"),
    "running": ("En cours", "blue", ":material/progress_activity:"),
    "done": ("Terminé", "green", ":material/check_circle:"),
    "approval": ("Accord requis", "orange", ":material/front_hand:"),
    "rejected": ("Rejeté", "red", ":material/cancel:"),
    "failed": ("Non résolu", "red", ":material/error:"),
}


def _blank_cards() -> dict[str, dict[str, Any]]:
    cards = {}
    for key, title, phase, _icon in AGENTS:
        cards[key] = {"title": title, "phase": phase, "status": "pending", "detail": []}
    return cards


def _configure(scenario: str, use_llm: bool, auto_approve: bool) -> None:
    """Prépare le processus Streamlit, qui n'a pas de terminal interactif."""
    os.environ["AIOPS_SCENARIO"] = scenario
    os.environ["AIOPS_EMBEDDINGS"] = "hash"
    os.environ["AIOPS_INGEST_LIMIT"] = "80"
    os.environ["AIOPS_FORCE_HITL"] = "1"
    os.environ.pop("AIOPS_DENY", None)
    os.environ.pop("AIOPS_DEMO_LOOP", None)
    if auto_approve:
        os.environ["AIOPS_AUTO_APPROVE"] = "1"
    else:
        os.environ.pop("AIOPS_AUTO_APPROVE", None)
    if use_llm:
        os.environ.pop("AIOPS_DISABLE_LLM", None)
    else:
        os.environ["AIOPS_DISABLE_LLM"] = "1"


def _ensure_session() -> None:
    if "cards" not in st.session_state:
        st.session_state.cards = _blank_cards()
        st.session_state.hitl = None
        st.session_state.graph = None
        st.session_state.config = None
        st.session_state.phase = "idle"
    if "incident" not in st.session_state:
        st.session_state.incident = {}


def _reset_run(description: str) -> None:
    st.session_state.graph = build_graph()
    st.session_state.config = {"configurable": {"thread_id": f"ui-{uuid.uuid4().hex[:8]}"}}
    st.session_state.cards = _blank_cards()
    st.session_state.incident = dict(new_incident(description))
    st.session_state.hitl = None
    st.session_state.phase = "running"
    st.session_state.pending = new_incident(description)


def _apply_custom(event: dict[str, Any]) -> None:
    agent = event.get("agent")
    if agent not in st.session_state.cards:
        return
    card = st.session_state.cards[agent]
    card["status"] = event.get("status", card["status"])
    if event.get("detail"):
        card["detail"] = [line for line in event["detail"] if line]
    if agent == "logs" and event.get("status") == "running" and int(event.get("iteration") or 1) > 1:
        for key in ("reasoning", "action", "verification"):
            st.session_state.cards[key]["status"] = "pending"
            st.session_state.cards[key]["detail"] = []


def _apply_update(update: dict[str, Any]) -> None:
    for payload in update.values():
        if isinstance(payload, dict):
            st.session_state.incident.update(payload)


def _interrupt_value(snapshot: Any) -> Any:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)


def _run_until_pause(pending: Any, board: Any) -> None:
    graph = st.session_state.graph
    config = st.session_state.config
    for chunk in graph.stream(pending, config, stream_mode=["updates", "custom"]):
        if isinstance(chunk, tuple) and len(chunk) == 2:
            mode, data = chunk
        else:
            mode, data = "updates", chunk
        if mode == "custom" and isinstance(data, dict):
            _apply_custom(data)
        elif isinstance(data, dict):
            _apply_update(data)
        _draw_board(board)
    snapshot = graph.get_state(config)
    st.session_state.incident = dict(snapshot.values)
    payload = _interrupt_value(snapshot)
    if payload is not None:
        st.session_state.hitl = payload
        st.session_state.phase = "hitl"
        st.session_state.cards["action"]["status"] = "approval"
        plan = payload.get("resolution_plan") if isinstance(payload, dict) else None
        if plan:
            st.session_state.cards["action"]["detail"] = list(plan)
    else:
        st.session_state.hitl = None
        st.session_state.phase = "done" if st.session_state.incident.get("is_resolved") else "stopped"
    _draw_board(board)


def _draw_board(board: Any) -> None:
    cards = st.session_state.cards
    with board.container():
        _draw_stepper(cards)
        columns = st.columns(3, vertical_alignment="top")
        for index, (key, title, _phase, icon) in enumerate(AGENTS):
            card = cards[key]
            label, color, badge_icon = _STATUS_BADGE.get(
                card["status"], (card["status"], "gray", ":material/schedule:")
            )
            with columns[index % 3]:
                with st.container(border=True, height="stretch"):
                    st.markdown(f"{icon} **{title}**")
                    st.badge(label, icon=badge_icon, color=color)
                    detail = card.get("detail") or []
                    if detail:
                        for line in detail[:3]:
                            st.caption(line)
                    else:
                        st.caption("En attente de preuves.")


def _draw_stepper(cards: dict[str, dict[str, Any]]) -> None:
    investigation_done = all(cards[key]["status"] == "done" for key in ("logs", "system", "security"))
    diagnosed = cards["reasoning"]["status"] == "done"
    acted = cards["action"]["status"] in {"done", "rejected"}
    verified = cards["verification"]["status"] == "done"
    stages = [
        ("Investigation", investigation_done or cards["logs"]["status"] == "running"),
        ("Diagnostic", diagnosed or cards["reasoning"]["status"] == "running"),
        ("Action", acted or cards["action"]["status"] in {"running", "approval"}),
        ("Vérifié", verified),
    ]
    with st.container(horizontal=True, gap="small"):
        for name, active in stages:
            st.badge(
                name,
                color="primary" if active else "gray",
                icon=":material/check_circle:" if active else ":material/schedule:",
            )


def _read_series(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.columns = [column.strip().lower() for column in frame.columns]
    frame = frame.rename(columns={"timestamp": "time"})
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["time", "value"])
    return frame


def _window_around_peak(frame: pd.DataFrame, size: int = 48) -> pd.DataFrame:
    if frame.empty:
        return frame
    peak = int(frame["value"].idxmax())
    position = frame.index.get_loc(peak)
    if isinstance(position, slice):
        position = position.start or 0
    start = max(0, int(position) - size // 2)
    end = min(len(frame), start + size)
    return frame.iloc[start:end].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_charts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fenêtre CPU réelle autour du pic, et série mémoire d'exemple."""
    cpu_frame = pd.DataFrame(columns=["time", "value"])
    best_peak = -1.0
    for path in sorted(metrics_dir().glob("*cpu*.csv")):
        series = _read_series(path)
        if series.empty:
            continue
        peak = float(series["value"].max())
        if peak > best_peak:
            best_peak = peak
            cpu_frame = _window_around_peak(series)
    memory_path = PROJECT_ROOT / "data" / "samples" / "memory" / "app_memory.csv"
    memory = _read_series(memory_path) if memory_path.exists() else pd.DataFrame(columns=["time", "value"])
    return cpu_frame, memory


def _after_values(path: Path) -> list[float]:
    if not path.is_file():
        return []
    frame = _read_series(path)
    return [round(float(value), 2) for value in frame["value"]]


def _draw_metrics(resolved: bool, scenario: str) -> None:
    st.subheader("Métriques avant et après", icon=":material/monitoring:")
    cpu, memory = load_charts()
    recover_resources = scenario != "ssh"
    left, right = st.columns(2)
    with left:
        with st.container(border=True, height="stretch"):
            st.markdown("**CPU**")
            if cpu.empty:
                st.info("Aucune série CPU disponible.", icon=":material/info:")
            else:
                before = [round(float(value), 2) for value in cpu["value"]]
                chart = pd.DataFrame({"Avant": before}, index=cpu["time"])
                after = _after_values(cpu_after_path()) if resolved and recover_resources else []
                if after:
                    width = min(len(before), len(after))
                    chart = chart.iloc[:width].copy()
                    chart["Après"] = after[:width]
                elif resolved:
                    chart["Après"] = before
                peak = max(before)
                after_peak = max(chart["Après"]) if "Après" in chart else None
                if after_peak is None:
                    alt = f"CPU, pic observé {peak:.1f} pour cent, courbe après pas encore écrite."
                else:
                    alt = f"CPU, pic {peak:.1f} pour cent avant, {after_peak:.1f} pour cent après."
                st.line_chart(
                    chart,
                    x_label="Heure",
                    y_label="CPU (%)",
                    height=260,
                    alt=alt,
                )
                if resolved and recover_resources and "Après" in chart:
                    st.caption(
                        f"Pic observé {peak:.1f} %. "
                        f"Fichier écrit {cpu_after_path().relative_to(PROJECT_ROOT).as_posix()} : "
                        f"max {max(chart['Après']):.1f} %."
                    )
                elif resolved:
                    st.caption("Scénario SSH : le blocage d'adresse ne modifie pas la courbe CPU.")
                else:
                    st.caption(
                        f"Pic observé {peak:.1f} %. "
                        "La courbe « Après » apparaît quand le CSV de runtime/ est écrit."
                    )
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Mémoire**")
            if memory.empty:
                st.info("Aucune série mémoire disponible.", icon=":material/info:")
            else:
                before = [round(float(value), 2) for value in memory["value"]]
                chart = pd.DataFrame({"Avant": before}, index=memory["time"])
                after = _after_values(memory_after_path()) if resolved and recover_resources else []
                if after:
                    width = min(len(before), len(after))
                    chart = chart.iloc[:width].copy()
                    chart["Après"] = after[:width]
                elif resolved:
                    chart["Après"] = before
                if "Après" in chart:
                    alt = (
                        f"Mémoire, début {before[0]:.0f}, fin avant {before[-1]:.0f}, "
                        f"fin après {chart['Après'].iloc[-1]:.0f}."
                    )
                else:
                    alt = f"Mémoire en hausse, de {before[0]:.0f} à {before[-1]:.0f}, fichier après pas encore écrit."
                st.line_chart(
                    chart,
                    x_label="Heure",
                    y_label="Mémoire",
                    height=260,
                    alt=alt,
                )
                if after:
                    st.caption(
                        "Série relue depuis "
                        f"{memory_after_path().relative_to(PROJECT_ROOT).as_posix()}. "
                        "Le CSV CloudWatch d'origine n'est pas modifié."
                    )
                else:
                    st.caption(
                        "Série d'exemple à dérive croissante. "
                        "Le fichier après apparaît dans runtime/metrics/ une fois l'incident vérifié."
                    )


def _draw_hitl(payload: dict[str, Any]) -> None:
    with st.container(border=True):
        st.error(
            payload.get("question") or "Approuver l'exécution du plan ?",
            icon=":material/front_hand:",
            title="Approbation requise avant toute action à risque",
        )
        st.badge(
            f"Risque {payload.get('risk_level', '?')}",
            icon=":material/warning:",
            color="red",
        )
        st.write(payload.get("root_cause") or "")
        for step in payload.get("resolution_plan") or []:
            st.write(f"- {step}")


def _diagnosis_source(logs: list[str]) -> str:
    for line in logs:
        if line.startswith("DIAG source="):
            return line.split(" risk=")[0].replace("DIAG source=", "")
    return "en attente"


def _draw_report() -> None:
    values = st.session_state.incident
    if not values or not values.get("root_cause"):
        return
    logs = list(values.get("action_logs") or [])
    risk = values.get("risk_level") or "—"
    resolved = "oui" if values.get("is_resolved") else "non"
    source = _diagnosis_source(logs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risque", risk, border=True, icon=":material/warning:")
    c2.metric("Itération", f"{values.get('iteration_count', 0)} / 3", border=True, icon=":material/refresh:")
    c3.metric("Résolu", resolved, border=True, icon=":material/task_alt:")
    c4.metric(
        "Diagnostic",
        "qwen2.5:7b" if source.startswith("qwen") else "repli local",
        border=True,
        icon=":material/psychology:",
    )

    left, right = st.columns(2)
    with left:
        with st.container(border=True, height="stretch"):
            st.subheader("Diagnostic", icon=":material/troubleshoot:")
            st.write(values.get("root_cause") or "")
            st.caption(f"Source : {source}")
            plan = values.get("resolution_plan") or []
            if plan:
                st.markdown("**Plan**")
                for step in plan:
                    st.write(f"- {step}")
    with right:
        with st.container(border=True, height="stretch"):
            st.subheader("Historique ServiceNow", icon=":material/history:")
            rag = values.get("rag_context") or []
            if rag:
                for line in rag:
                    st.write(f"- {line}")
            else:
                st.write("Aucun ticket proche.")

    with st.expander("Preuves des trois agents", expanded=True):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Logs**")
            for line in values.get("logs_findings") or []:
                st.write(line)
        with b:
            st.markdown("**Métriques**")
            for line in values.get("metrics_findings") or []:
                st.write(line)
        with c:
            st.markdown("**Sécurité**")
            for line in values.get("security_findings") or []:
                st.write(line)
    files = written_files()
    if files:
        with st.expander("Fichiers écrits sur ce PC", expanded=True):
            for path in files:
                try:
                    label = path.resolve().relative_to(PROJECT_ROOT).as_posix()
                except ValueError:
                    label = str(path)
                st.write(label)
    if logs:
        with st.expander("Journal d'actions", expanded=False):
            for line in logs:
                st.write(line)


def _draw_trained_model() -> None:
    """Score du modèle de délai, séparé du diagnostic de la panne en cours."""
    st.subheader("Modèle entraîné", icon=":material/model_training:")
    st.caption(
        "Régression logistique. Elle estime si un ancien ticket a respecté son délai. "
        "Elle n'écrit pas la cause de la panne en cours."
    )
    report = load_report()
    if not report:
        st.info(format_report(), icon=":material/info:")
        return
    model = report["model"]["test"]
    baseline = report["baseline_most_frequent"]["test"]
    counts = report["counts"]
    cards = st.columns(4)
    cards[0].metric("F1 du modèle", f"{model['f1_macro']:.3f}".replace(".", ","), border=True)
    cards[1].metric("F1 majoritaire", f"{baseline['f1_macro']:.3f}".replace(".", ","), border=True)
    cards[2].metric(
        "Accuracy du modèle",
        f"{model['accuracy']:.3f}".replace(".", ","),
        border=True,
    )
    cards[3].metric(
        "Accuracy majoritaire",
        f"{baseline['accuracy']:.3f}".replace(".", ","),
        border=True,
    )
    st.caption(
        f"Jeu de test : {counts['test']} incidents clos. "
        "Découpage 70 % entraînement, 15 % validation, 15 % test."
    )


def main() -> None:
    st.set_page_config(
        page_title="AIOps — incidents",
        page_icon=":material/monitor_heart:",
        layout="wide",
    )
    _ensure_session()

    st.title("Monitor d'incidents", icon=":material/monitor_heart:")
    st.caption("Six agents. Pause humaine si le risque est élevé.")

    with st.sidebar:
        st.header("Scénario", icon=":material/crisis_alert:")
        scenario_id = st.selectbox(
            "Incident",
            options=list(SCENARIOS),
            format_func=lambda key: SCENARIOS[key]["label"],
        )
        st.write(SCENARIOS[scenario_id]["description"])
        use_llm = st.toggle(
            "Diagnostic par Ollama (qwen2.5:7b)",
            value=True,
            help="Activé : le modèle rédige la cause. Désactivé : des règles locales la rédigent.",
        )
        auto_approve = st.toggle(
            "Approuver automatiquement",
            value=False,
            help="Activé : un risque élevé passe sans clic. Désactivé : l'écran attend Approuver ou Rejeter.",
        )
        launch = st.button(
            "Lancer l'investigation",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )
        st.caption(
            "Les scénarios SSH et combiné demandent une validation. "
            "Après accord, les fichiers sont écrits dans runtime/ sur ce PC."
        )

    _configure(scenario_id, use_llm, auto_approve)
    board = st.empty()
    _draw_board(board)

    if launch:
        st.session_state.active_scenario = scenario_id
        _reset_run(SCENARIOS[scenario_id]["description"])
        with st.spinner("Les agents parcourent les logs, les métriques et l'historique…"):
            _run_until_pause(st.session_state.pending, board)
        st.rerun()

    hitl = st.session_state.hitl
    if isinstance(hitl, dict):
        _draw_hitl(hitl)
        approve, reject = st.columns(2)
        approved = approve.button(
            "Approuver l'action",
            type="primary",
            icon=":material/check:",
            width="stretch",
        )
        rejected = reject.button("Rejeter", icon=":material/close:", width="stretch")
        if approved or rejected:
            st.session_state.hitl = None
            st.session_state.phase = "running"
            with st.spinner("Reprise du graphe…"):
                _run_until_pause(Command(resume=bool(approved)), board)
            st.rerun()
    elif st.session_state.phase == "idle":
        st.info(
            "Choisissez un scénario dans le panneau latéral, puis lancez l'investigation.",
            icon=":material/info:",
        )

    _draw_report()
    resolved = bool(st.session_state.incident.get("is_resolved"))
    _draw_metrics(resolved, st.session_state.get("active_scenario", scenario_id))
    _draw_trained_model()


if __name__ == "__main__":
    main()
