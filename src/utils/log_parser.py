"""Parseurs de logs Linux (Loghub) et Apache (module 1).

Signatures demandées : HTTP 500, HTTP 503, Out of memory, kernel panic,
Failed password. Les extraits Loghub réels parlent surtout
d'« authentication failure » (sshd) et de ``[error]`` Apache (mod_jk) :
ces formes sont classées aussi, pour que l'investigation voie les données
réellement présentes dans ``data/Linux`` et ``data/Apache``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.utils.paths import data_root, resolve_dataset_dir

LogSource = str

_LINUX_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kernel_panic", re.compile(r"kernel panic", re.IGNORECASE)),
    ("oom", re.compile(r"out of memory|\boom-killer\b|out of mem", re.IGNORECASE)),
    ("failed_password", re.compile(r"failed password", re.IGNORECASE)),
    (
        "auth_failure",
        re.compile(
            r"authentication failure|failed password|invalid user|user unknown",
            re.IGNORECASE,
        ),
    ),
    ("alert", re.compile(r"\balert\b|\bfatal\b", re.IGNORECASE)),
)

_APACHE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("http_500", re.compile(r"\b500\b|internal server error", re.IGNORECASE)),
    ("http_503", re.compile(r"\b503\b|service unavailable", re.IGNORECASE)),
    ("apache_error", re.compile(r"\[error\]|\[emerg\]|\[crit\]", re.IGNORECASE)),
)

_CATEGORY_LABELS: dict[str, str] = {
    "http_500": "HTTP 500",
    "http_503": "HTTP 503",
    "oom": "Out of memory",
    "kernel_panic": "kernel panic",
    "failed_password": "Failed password",
    "auth_failure": "Échec d'authentification SSH",
    "apache_error": "Erreur Apache",
    "alert": "Alerte système",
}

_MAX_LINES_PER_FILE = 200_000


@dataclass(frozen=True)
class LogEvent:
    """Une ligne de log retenue par une signature."""

    source: LogSource
    path: str
    line_number: int
    line: str
    category: str


def category_label(category: str) -> str:
    return _CATEGORY_LABELS.get(category, category)


def _classify(line: str, rules: tuple[tuple[str, re.Pattern[str]], ...]) -> str | None:
    for name, pattern in rules:
        if pattern.search(line):
            return name
    return None


def _iter_log_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".log", ".txt"}:
            files.append(path)
    return files


def _scan_file(
    path: Path,
    source: LogSource,
    rules: tuple[tuple[str, re.Pattern[str]], ...],
) -> list[LogEvent]:
    events: list[LogEvent] = []
    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except OSError:
        return events
    with handle:
        for index, raw in enumerate(handle, start=1):
            if index > _MAX_LINES_PER_FILE:
                break
            line = raw.strip()
            if not line:
                continue
            category = _classify(line, rules)
            if category is None:
                continue
            events.append(
                LogEvent(
                    source=source,
                    path=str(path),
                    line_number=index,
                    line=line,
                    category=category,
                )
            )
    return events


def linux_dirs() -> list[Path]:
    dirs = [resolve_dataset_dir("Linux"), data_root() / "samples" / "linux"]
    return [path for path in dirs if path.exists()]


def apache_dirs() -> list[Path]:
    dirs = [resolve_dataset_dir("Apache"), data_root() / "samples" / "apache"]
    return [path for path in dirs if path.exists()]


def scan_linux_logs(directories: list[Path] | None = None) -> list[LogEvent]:
    """Parcourt les logs Linux et retient panics, OOM, mots de passe, SSH."""
    found: list[LogEvent] = []
    for directory in directories if directories is not None else linux_dirs():
        for path in _iter_log_files(directory):
            found.extend(_scan_file(path, "linux", _LINUX_RULES))
    return found


def scan_apache_logs(directories: list[Path] | None = None) -> list[LogEvent]:
    """Parcourt les logs Apache (HTTP 500/503 et niveaux error/crit)."""
    found: list[LogEvent] = []
    for directory in directories if directories is not None else apache_dirs():
        for path in _iter_log_files(directory):
            found.extend(_scan_file(path, "apache", _APACHE_RULES))
    return found


def scan_all_logs() -> list[LogEvent]:
    """Union des événements Linux et Apache."""
    return scan_linux_logs() + scan_apache_logs()


def summarize_events(events: list[LogEvent], examples: int = 1) -> list[str]:
    """Agrège par catégorie : volume + un extrait court."""
    grouped: dict[str, list[LogEvent]] = {}
    for event in events:
        grouped.setdefault(event.category, []).append(event)

    summaries: list[str] = []
    for category, items in grouped.items():
        sample = items[0]
        excerpt = sample.line
        if len(excerpt) > 180:
            excerpt = excerpt[:177] + "..."
        file_name = Path(sample.path).name
        summaries.append(
            f"{category_label(category)} : {len(items)} occurrence(s) "
            f"dans {file_name}:{sample.line_number} — {excerpt}"
        )
        for extra in items[1:examples]:
            summaries.append(f"  exemple supplémentaire : {extra.line[:180]}")
    return summaries
