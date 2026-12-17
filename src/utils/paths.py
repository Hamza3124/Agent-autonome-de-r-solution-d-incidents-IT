"""Chemins des datasets (module 1).

Le dossier ``data/`` du projet est la source officielle. S'il est absent
(avant création des liens), on retombe sur ``dataset/`` à la racine du
workspace, où sont déjà les extraits Loghub, NAB et ServiceNow.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent


def data_root() -> Path:
    """Racine des données : ``AIOPS_DATA_DIR`` ou ``<projet>/data``."""
    override = os.environ.get("AIOPS_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return PROJECT_ROOT / "data"


def _fallback_allowed() -> bool:
    """Le repli vers ``../dataset`` ne s'applique pas si un dossier de données est imposé."""
    return not os.environ.get("AIOPS_DATA_DIR")


def resolve_dataset_dir(name: str) -> Path:
    """Retourne ``data/<name>`` s'il existe, sinon ``dataset/<name>``."""
    primary = data_root() / name
    if primary.exists():
        return primary
    if _fallback_allowed():
        fallback = WORKSPACE_ROOT / "dataset" / name
        if fallback.exists():
            return fallback
    return primary


def incident_csv_path() -> Path:
    """CSV ServiceNow UCI (``incident_event_log.csv``)."""
    primary = data_root() / "incident_event_log.csv"
    if primary.exists():
        return primary
    if _fallback_allowed():
        fallback = WORKSPACE_ROOT / "dataset" / "incident_event_log.csv"
        if fallback.exists():
            return fallback
    return primary
