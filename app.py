"""Dashboard Streamlit du monitor d'incidents (module 3).

Lance les six agents via le graphe LangGraph, suspend l'exécution quand
``requires_approval`` est vrai, puis compare le CPU et la RAM avant et
après les fichiers écrits dans ``runtime/``.

    streamlit run app.py
"""

from __future__ import annotations

import html
import os
import re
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

_MOTION_CSS = """
<style>
@keyframes aiops-drift {
  from { transform: translate3d(0, 0, 0) scale(1); }
  to { transform: translate3d(7vw, 5vh, 0) scale(1.14); }
}
@keyframes aiops-glow {
  0%, 100% { box-shadow: 0 0 0 rgba(94, 92, 230, 0); }
  50% { box-shadow: 0 0 36px rgba(94, 92, 230, 0.38); }
}
@import url("https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap");
body { background: var(--aiops-bg) !important; }
.stApp { background: transparent !important; }
.aiops-log {
  font-family: "JetBrains Mono", "Fira Code", ui-monospace, monospace;
  line-height: 1.5;
  font-size: 12.5px;
  color: var(--aiops-text);
  margin: 0 0 0.35rem;
  word-break: break-word;
}
.aiops-log .crit { color: var(--aiops-crit); }
.aiops-log .warn { color: var(--aiops-warn); }
.aiops-log .ok { color: var(--aiops-ok); }
.aiops-kpi {
  font-size: 1.55rem;
  font-weight: 650;
  line-height: 1.2;
  margin: 0.15rem 0 0;
}
.aiops-badge {
  display: inline-block;
  font-family: "JetBrains Mono", "Fira Code", ui-monospace, monospace;
  font-size: 0.82rem;
  line-height: 1.4;
  padding: 0.15rem 0.5rem;
  border-radius: 999px;
  border: 1px solid var(--aiops-line);
  background: var(--aiops-chip);
  color: var(--aiops-text);
}
.aiops-ticket {
  border: 1px solid var(--aiops-line);
  border-radius: 0.7rem;
  padding: 0.55rem 0.7rem;
  margin: 0 0 0.55rem;
  background: var(--aiops-chip);
  box-shadow: 0 8px 20px rgba(0, 0, 0, 0.18);
}
.aiops-ticket-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  align-items: center;
}
.aiops-tag {
  font-size: 0.75rem;
  line-height: 1.4;
  color: var(--aiops-muted);
  border: 1px solid var(--aiops-line);
  border-radius: 999px;
  padding: 0.05rem 0.45rem;
}
body::before,
body::after,
.stApp::before {
  content: "";
  position: fixed;
  width: 46vw;
  height: 46vw;
  border-radius: 50%;
  filter: blur(88px);
  opacity: var(--aiops-orb);
  pointer-events: none;
  z-index: 0;
  animation: aiops-drift 18s ease-in-out infinite alternate;
}
body::before { background: #5e5ce6; top: -18vw; left: -12vw; }
body::after { background: #0f9d8a; right: -16vw; top: 16vh; animation-duration: 24s; }
.stApp::before {
  background: #d6409f;
  left: 26vw;
  bottom: -22vw;
  animation-duration: 21s;
  animation-delay: -5s;
}
[class*="st-key-board-"] [data-testid="stHorizontalBlock"] {
  align-items: stretch;
}
[class*="st-key-agent-"],
.st-key-panel-cpu,
.st-key-panel-memory,
.st-key-panel-diag,
.st-key-panel-history,
.st-key-panel-model,
[class*="st-key-kpi-"] {
  border: 1px solid var(--aiops-line) !important;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
  background: var(--aiops-card);
  height: 100%;
  transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
}
[class*="st-key-agentlog-"] {
  max-height: 132px;
  overflow-y: auto;
  scrollbar-width: thin;
  scrollbar-color: rgba(148, 163, 184, 0.45) transparent;
}
[class*="st-key-agentlog-"]::-webkit-scrollbar { width: 6px; }
[class*="st-key-agentlog-"]::-webkit-scrollbar-thumb {
  background: rgba(148, 163, 184, 0.38);
  border-radius: 99px;
}
[class*="st-key-stepper-"] [data-testid="stMarkdownContainer"] span,
[class*="st-key-stepper-"] span {
  border: 1px solid var(--aiops-step) !important;
  background: var(--aiops-step-bg) !important;
  color: var(--aiops-text) !important;
}
.st-key-help-launch { margin-top: 1.35rem; padding-top: 0.25rem; }
.st-key-panel-diag [data-testid="stHorizontalBlock"] { align-items: center; }
[class*="st-key-agent-"]:hover,
.st-key-panel-cpu:hover,
.st-key-panel-memory:hover,
.st-key-panel-diag:hover,
.st-key-panel-history:hover,
.st-key-panel-model:hover { transform: translateY(-4px); }
[class*="st-key-agent-"][class*="-running"],
[class*="st-key-agent-"][class*="-approval"] {
  animation: aiops-glow 2.2s ease-in-out infinite;
}
.st-key-launch button,
.st-key-approve button,
.st-key-reject button {
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.st-key-launch button:hover,
.st-key-approve button:hover,
.st-key-reject button:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 28px rgba(94, 92, 230, 0.4);
}
@media (prefers-reduced-motion: reduce) {
  body::before,
  body::after,
  .stApp::before,
  [class*="st-key-agent-"],
  .st-key-launch button,
  .st-key-approve button,
  .st-key-reject button,
  .st-key-panel-cpu,
  .st-key-panel-memory,
  .st-key-panel-diag,
  .st-key-panel-history,
  .st-key-panel-model {
    animation: none !important;
    transition: none !important;
  }
}
</style>
"""


def _install_motion() -> None:
    """Fond lumineux et cartes animées. Le mouvement s'arrête si le système le demande."""
    theme = "dark"
    try:
        theme = st.context.theme.type or "dark"
    except Exception:
        theme = "dark"
    dark = theme != "light"
    tokens = {
        "bg": "#0B0C11" if dark else "#FFFFFF",
        "orb": "0.16" if dark else "0.09",
        "text": "#E9E9F1" if dark else "#14151C",
        "muted": "#A1A1B5" if dark else "#5A5B6B",
        "card": "#12131A" if dark else "#FFFFFF",
        "chip": "rgba(255, 255, 255, 0.04)" if dark else "#F4F4F8",
        "line": "rgba(255, 255, 255, 0.08)" if dark else "rgba(20, 21, 28, 0.12)",
        "step": "rgba(255, 255, 255, 0.34)" if dark else "rgba(20, 21, 28, 0.28)",
        "step_bg": "#1C1E2A" if dark else "#EEF0FF",
        "crit": "#F87171" if dark else "#B91C1C",
        "warn": "#FBBF24" if dark else "#B45309",
        "ok": "#34D399" if dark else "#047857",
    }
    css_vars = "; ".join(
        f"--aiops-{name.replace('_', '-')}: {value}" for name, value in tokens.items()
    )
    st.html(f"<style>:root {{ {css_vars}; }}</style>{_MOTION_CSS}")


_CRITICAL = (
    (re.compile(r"Out of memory", re.IGNORECASE), "crit"),
    (re.compile(r"kernel panic", re.IGNORECASE), "crit"),
    (re.compile(r"\bERROR\b", re.IGNORECASE), "crit"),
    (re.compile(r"CPU critique", re.IGNORECASE), "warn"),
    (re.compile(r"99\.9\s*%"), "warn"),
)
_OK_WORDS = re.compile(r"\b(active|nominal|Terminé)\b", re.IGNORECASE)
_TICKET = re.compile(
    r"^(?P<number>\S+)\s*\|\s*u_symptom=(?P<symptom>.*?)\s*\|\s*"
    r"close_code=(?P<code>.*?)\s*\|\s*(?P<doc>.*)$"
)
_FIELD = re.compile(
    r"(État|Priorité|Impact|Symptôme)\s+([^.]*)\."
)


def _log_html(text: str) -> str:
    """Ligne de preuve en police fixe, avec les mots critiques colorés."""
    escaped = html.escape(text)
    marks: list[tuple[int, int, str]] = []
    for pattern, kind in _CRITICAL:
        for match in pattern.finditer(escaped):
            marks.append((match.start(), match.end(), kind))
    for match in _OK_WORDS.finditer(escaped):
        marks.append((match.start(), match.end(), "ok"))
    marks.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    chosen: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, kind in marks:
        if start < cursor:
            continue
        chosen.append((start, end, kind))
        cursor = end
    parts: list[str] = []
    cursor = 0
    for start, end, kind in chosen:
        parts.append(escaped[cursor:start])
        parts.append(f'<span class="{kind}">{escaped[start:end]}</span>')
        cursor = end
    parts.append(escaped[cursor:])
    return f'<p class="aiops-log">{"".join(parts)}</p>'


def _ticket_card(line: str) -> str:
    """Mini-carte d'un ticket ServiceNow. Le texte brut reste si le format change."""
    match = _TICKET.match(line.strip())
    if not match:
        return f'<div class="aiops-ticket">{_log_html(line)}</div>'
    fields = {name: value.strip() for name, value in _FIELD.findall(match.group("doc"))}
    state = fields.get("État") or "—"
    tags = [
        f"Symptôme {html.escape(fields.get('Symptôme') or match.group('symptom'))}",
        f"Priorité {html.escape(fields.get('Priorité') or '—')}",
        f"Impact {html.escape(fields.get('Impact') or '—')}",
        f"Clôture {html.escape(match.group('code'))}",
    ]
    chips = "".join(f'<span class="aiops-tag">{tag}</span>' for tag in tags)
    return (
        '<div class="aiops-ticket"><div class="aiops-ticket-row">'
        f'<span class="aiops-badge">{html.escape(match.group("number"))}</span>'
        f'<span class="aiops-tag">{html.escape(state)}</span>'
        f"{chips}</div></div>"
    )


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
    # Le tableau est redessiné à chaque événement. Les clés doivent rester uniques.
    st.session_state.board_draw = int(st.session_state.get("board_draw", 0)) + 1
    draw = st.session_state.board_draw
    with board.container():
        with st.container(key=f"board-{draw}"):
            _draw_stepper(cards, draw)
            columns = st.columns(3, vertical_alignment="top")
            for index, (key, title, _phase, icon) in enumerate(AGENTS):
                card = cards[key]
                label, color, badge_icon = _STATUS_BADGE.get(
                    card["status"], (card["status"], "gray", ":material/schedule:")
                )
                with columns[index % 3]:
                    with st.container(
                        border=True,
                        height="stretch",
                        key=f"agent-{key}-{card['status']}-{draw}",
                    ):
                        st.markdown(f"{icon} **{title}**")
                        st.badge(label, icon=badge_icon, color=color)
                        detail = card.get("detail") or []
                        with st.container(border=False, key=f"agentlog-{key}-{draw}"):
                            if detail:
                                for line in detail:
                                    st.html(_log_html(line))
                            else:
                                st.caption("En attente de preuves.")


def _draw_stepper(cards: dict[str, dict[str, Any]], draw: int) -> None:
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
    with st.container(horizontal=True, gap="small", key=f"stepper-{draw}"):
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
        with st.container(border=True, height="stretch", key="panel-cpu"):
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
        with st.container(border=True, height="stretch", key="panel-memory"):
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
    risk = str(values.get("risk_level") or "—")
    resolved = bool(values.get("is_resolved"))
    source = _diagnosis_source(logs)
    risk_color = {
        "LOW": "#10b981",
        "MEDIUM": "#f59e0b",
        "HIGH": "#ef4444",
        "CRITICAL": "#ef4444",
    }.get(risk.upper(), "#e9e9f1")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True, key="kpi-risk"):
            st.caption("Risque")
            st.html(f'<p class="aiops-kpi" style="color:{risk_color}">{html.escape(risk)}</p>')
    with c2:
        with st.container(border=True, key="kpi-iter"):
            st.caption("Itération")
            st.html(
                f'<p class="aiops-kpi">{html.escape(str(values.get("iteration_count", 0)))} / 3</p>'
            )
    with c3:
        with st.container(border=True, key="kpi-resolved"):
            st.caption("Résolu")
            word = "Oui" if resolved else "Non"
            color = "#10b981" if resolved else "#ef4444"
            st.html(f'<p class="aiops-kpi" style="color:{color}">{word}</p>')
    with c4:
        with st.container(border=True, key="kpi-model"):
            st.caption("Diagnostic")
            model = "qwen2.5:7b" if source.startswith("qwen") else "repli local"
            st.html(f'<span class="aiops-badge">{html.escape(model)}</span>')

    left, right = st.columns(2)
    with left:
        with st.container(border=True, height="stretch", key="panel-diag"):
            title_col, source_col = st.columns([2, 3], vertical_alignment="center")
            title_col.subheader("Diagnostic", icon=":material/troubleshoot:")
            source_col.markdown(f":violet-badge[Source : {source}]")
            st.write(values.get("root_cause") or "")
            plan = values.get("resolution_plan") or []
            if plan:
                st.markdown("**Plan**")
                for index, step in enumerate(plan, start=1):
                    st.markdown(f"{index}. {step}")
    with right:
        with st.container(border=True, height="stretch", key="panel-history"):
            st.subheader("Historique ServiceNow", icon=":material/history:")
            rag = values.get("rag_context") or []
            if rag:
                for line in rag:
                    st.html(_ticket_card(line))
            else:
                st.write("Aucun ticket proche.")

    with st.expander("Preuves des trois agents", expanded=True):
        a, b, c = st.columns(3)
        with a:
            with st.container(key="proof-logs"):
                st.markdown("**Logs**")
                for line in values.get("logs_findings") or []:
                    st.html(_log_html(line))
        with b:
            with st.container(key="proof-metrics"):
                st.markdown("**Métriques**")
                for line in values.get("metrics_findings") or []:
                    st.html(_log_html(line))
        with c:
            with st.container(key="proof-security"):
                st.markdown("**Sécurité**")
                for line in values.get("security_findings") or []:
                    st.html(_log_html(line))
    files = written_files()
    if files:
        with st.expander("Fichiers écrits sur ce PC", expanded=True):
            with st.container(key="written-files"):
                for path in files:
                    try:
                        label = path.resolve().relative_to(PROJECT_ROOT).as_posix()
                    except ValueError:
                        label = str(path)
                    st.html(_log_html(label))
    if logs:
        with st.expander("Journal d'actions", expanded=False):
            with st.container(key="action-log"):
                for line in logs:
                    st.html(_log_html(line))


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
    with st.container(key="panel-model"):
        _draw_model_scores(report)


def _draw_model_scores(report: dict[str, Any]) -> None:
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
    st.session_state.board_draw = 0
    _install_motion()

    running = st.session_state.phase == "running"
    title = ":shimmer[Monitor d'incidents]" if running else "Monitor d'incidents"
    st.title(title, icon=":material/monitor_heart:")
    st.caption(
        ":shimmer[Les agents parcourent les preuves.]"
        if running
        else "Six agents. Pause humaine si le risque est élevé."
    )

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
            key="launch",
        )
        with st.container(key="help-launch"):
            st.caption(
                "La validation humaine est requise dès que le risque est évalué à **HIGH**, "
                "quel que soit le scénario. Après accord, les actions simulées sont écrites "
                "dans `runtime/` sur ce PC (aucune commande système `systemctl` ou "
                "`iptables` n'est exécutée)."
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
            key="approve",
        )
        rejected = reject.button(
            "Rejeter",
            icon=":material/close:",
            width="stretch",
            key="reject",
        )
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
