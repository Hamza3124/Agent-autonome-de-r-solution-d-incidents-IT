"""Erreurs du modèle de délai sur le même jeu de test que l'entraînement.

Le découpage reprend train_sla : 70 / 15 / 15, stratifié, random_state=42.
Le modèle relu est celui déjà sauvegardé, pour que les comptes collent
au F1 affiché.
"""

from __future__ import annotations

import json
from collections import Counter

import joblib
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.training.train_sla import FEATURES, MODEL_PATH, PROJECT_ROOT, load_closed_frame

ERRORS_PATH = PROJECT_ROOT / "models" / "sla_errors.json"
SUMMARY_PATH = PROJECT_ROOT / "models" / "sla_errors.md"


def _test_frame(data: pd.DataFrame) -> pd.DataFrame:
    features = data[FEATURES]
    labels = data["sla_label"]
    _x_train, x_rest, _y_train, y_rest = train_test_split(
        features, labels, test_size=0.30, stratify=labels, random_state=42
    )
    _x_val, x_test, _y_val, _y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42
    )
    held = data.loc[x_test.index].copy()
    return held


def _top(counter: Counter[str], limit: int = 5) -> list[dict[str, object]]:
    return [{"valeur": name, "erreurs": int(count)} for name, count in counter.most_common(limit)]


def _examples(frame: pd.DataFrame, limit: int = 5) -> list[dict[str, str]]:
    rows = []
    for _, row in frame.head(limit).iterrows():
        rows.append(
            {
                "number": str(row.get("number") or ""),
                "category": str(row.get("category") or ""),
                "u_symptom": str(row.get("u_symptom") or ""),
                "priority": str(row.get("priority") or ""),
                "reel": str(row.get("sla_label") or ""),
                "predit": str(row.get("predit") or ""),
            }
        )
    return rows


def analyze() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError("Modèle absent. Lancer d'abord : python -m src.training.train_sla")
    data = load_closed_frame()
    held = _test_frame(data)
    model = joblib.load(MODEL_PATH)
    held["predit"] = model.predict(held[FEATURES])
    missed = held[held["predit"] != held["sla_label"]]
    false_ok = missed[(missed["predit"] == "respecté") & (missed["sla_label"] == "non respecté")]
    false_late = missed[(missed["predit"] == "non respecté") & (missed["sla_label"] == "respecté")]
    f1 = float(f1_score(held["sla_label"], held["predit"], average="macro"))

    symptom_classes = data.groupby("u_symptom")["sla_label"].nunique()
    mixed_symptoms = set(symptom_classes[symptom_classes > 1].index.astype(str))
    mixed_errors = int(missed["u_symptom"].astype(str).isin(mixed_symptoms).sum())

    report = {
        "test": int(len(held)),
        "erreurs": int(len(missed)),
        "f1_macro": round(f1, 4),
        "faux_delai_tenu": int(len(false_ok)),
        "faux_delai_manque": int(len(false_late)),
        "classes": {
            "respecté": int((data["sla_label"] == "respecté").sum()),
            "non respecté": int((data["sla_label"] == "non respecté").sum()),
        },
        "symptomes_dans_les_deux_classes": int(len(mixed_symptoms)),
        "erreurs_sur_symptome_partage": mixed_errors,
        "categories_en_erreur": _top(Counter(missed["category"].astype(str))),
        "symptomes_en_erreur": _top(Counter(missed["u_symptom"].astype(str))),
        "priorites_en_erreur": _top(Counter(missed["priority"].astype(str))),
        "exemples_faux_delai_tenu": _examples(false_ok),
        "exemples_faux_delai_manque": _examples(false_late),
    }
    return report


def format_summary(report: dict) -> str:
    cats = ", ".join(
        f"{item['valeur']} ({item['erreurs']})" for item in report["categories_en_erreur"][:3]
    )
    symptoms = ", ".join(
        f"{item['valeur']} ({item['erreurs']})" for item in report["symptomes_en_erreur"][:3]
    )
    held_ids = ", ".join(item["number"] for item in report["exemples_faux_delai_tenu"])
    late_ids = ", ".join(item["number"] for item in report["exemples_faux_delai_manque"])
    return (
        f"Sur {report['test']} tickets de test, le modèle se trompe {report['erreurs']} fois "
        f"(F1 macro {report['f1_macro']:.3f}). "
        f"{report['faux_delai_tenu']} tickets sont prédits « respecté » alors que le délai est manqué. "
        f"{report['faux_delai_manque']} tickets sont prédits « non respecté » alors que le délai est tenu. "
        f"Les catégories les plus touchées : {cats}. "
        f"Les symptômes les plus touchés : {symptoms}. "
        f"Exemples de faux « délai tenu » : {held_ids}. "
        f"Exemples de faux « délai manqué » : {late_ids}. "
        f"{report['symptomes_dans_les_deux_classes']} symptômes apparaissent dans les deux classes, "
        f"et {report['erreurs_sur_symptome_partage']} erreurs portent sur un de ces symptômes. "
        "Le CSV ne contient pas de texte libre, seulement des codes : deux tickets au même profil "
        "peuvent finir l'un dans le délai et l'autre hors délai. "
        f"Les classes sont déséquilibrées : {report['classes']['respecté']} délais tenus "
        f"contre {report['classes']['non respecté']} délais manqués."
    )


def main() -> int:
    report = analyze()
    ERRORS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(format_summary(report) + "\n", encoding="utf-8")
    print(format_summary(report))
    print(f"Détail : {ERRORS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
