"""Prédit si un incident clos a respecté son SLA.

Une ligne par numéro d'incident (état Closed). Les attributs sont ceux
connus à l'ouverture : catégorie, symptôme, impact, urgence, priorité,
contact. Le code de clôture n'est pas une variable d'entrée.

Découpage stratifié : 70 % entraînement, 15 % validation, 15 % test.
Le modèle sauvegardé est celui ajusté sur l'entraînement seul, pour que
les chiffres du test correspondent au fichier.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.rag.vector_store import load_incident_rows
from src.utils.paths import PROJECT_ROOT

FEATURES = [
    "category",
    "subcategory",
    "u_symptom",
    "impact",
    "urgency",
    "priority",
    "contact_type",
]
TARGET = "made_sla"
MODEL_PATH = PROJECT_ROOT / "models" / "sla_logreg.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def load_closed_frame(limit: int = 1_000_000) -> pd.DataFrame:
    """Une fiche par incident clos, avec la cible SLA en français."""
    rows = load_incident_rows(limit=limit)
    closed = [row for row in rows if (row.get("incident_state") or "").lower() == "closed"]
    frame = pd.DataFrame(closed)
    if frame.empty:
        return frame
    for column in FEATURES:
        if column not in frame.columns:
            frame[column] = "missing"
        frame[column] = frame[column].fillna("missing").replace("", "missing")
    sla = frame[TARGET].astype(str).str.lower()
    frame["sla_label"] = sla.map({"true": "respecté", "false": "non respecté"}).fillna("inconnu")
    frame = frame[frame["sla_label"] != "inconnu"]
    return frame


def _scores(model, features: pd.DataFrame, labels: pd.Series) -> dict[str, float]:
    predicted = model.predict(features)
    return {
        "accuracy": round(float(accuracy_score(labels, predicted)), 4),
        "f1_macro": round(float(f1_score(labels, predicted, average="macro")), 4),
    }


def train_and_evaluate(frame: pd.DataFrame | None = None, random_state: int = 42) -> dict:
    """Ajuste la régression logistique et la compare à la classe majoritaire."""
    data = frame if frame is not None else load_closed_frame()
    if data.empty or data["sla_label"].nunique() < 2:
        raise RuntimeError("Pas assez d'incidents clos pour entraîner le modèle SLA.")

    features = data[FEATURES]
    labels = data["sla_label"]
    x_train, x_rest, y_train, y_rest = train_test_split(
        features, labels, test_size=0.30, stratify=labels, random_state=random_state
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=random_state
    )

    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
    preprocess = ColumnTransformer([("cat", encoder, FEATURES)])
    baseline = make_pipeline(preprocess, DummyClassifier(strategy="most_frequent"))
    model = make_pipeline(
        preprocess,
        LogisticRegression(max_iter=500, class_weight="balanced"),
    )
    baseline.fit(x_train, y_train)
    model.fit(x_train, y_train)

    report = {
        "algorithm": "LogisticRegression + OneHotEncoder",
        "target": "made_sla (respecté / non respecté)",
        "features": FEATURES,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "counts": {
            "incidents": int(len(data)),
            "train": int(len(x_train)),
            "validation": int(len(x_val)),
            "test": int(len(x_test)),
        },
        "class_balance": {str(name): int(count) for name, count in labels.value_counts().items()},
        "baseline_most_frequent": {
            "validation": _scores(baseline, x_val, y_val),
            "test": _scores(baseline, x_test, y_test),
        },
        "model": {
            "validation": _scores(model, x_val, y_val),
            "test": _scores(model, x_test, y_test),
        },
    }
    return {"report": report, "model": model}


def save_artifacts(result: dict) -> None:
    import joblib

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["model"], MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(result["report"], ensure_ascii=False, indent=2), encoding="utf-8")


def load_report() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def format_report(report: dict | None = None) -> str:
    """Une phrase pour la démo, à partir des métriques déjà calculées."""
    data = report if report is not None else load_report()
    if not data:
        return "Modèle SLA non entraîné. Lancer : python -m src.training.train_sla"
    model = data["model"]["test"]
    baseline = data["baseline_most_frequent"]["test"]
    counts = data["counts"]
    return (
        f"SLA — régression logistique, test {counts['test']} incidents : "
        f"F1 macro {model['f1_macro']:.3f} (majoritaire {baseline['f1_macro']:.3f}), "
        f"accuracy {model['accuracy']:.3f} (majoritaire {baseline['accuracy']:.3f})."
    )


def main() -> int:
    result = train_and_evaluate()
    save_artifacts(result)
    print(format_report(result["report"]))
    print(f"Modèle : {MODEL_PATH}")
    print(f"Métriques : {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
