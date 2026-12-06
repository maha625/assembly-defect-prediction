from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from schema import CATEGORICAL_FEATURES, FEATURE_FAMILY, LABELS_FR

SEED = 42


def _build_pipeline(feature_cols: list[str]) -> Pipeline:
    cat_cols = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    rf = RandomForestClassifier(random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", preprocessor), ("rf", rf)])


def _prepare_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Les variables catégorielles sont passées en texte (ex. Poka-yoke 0/1 -> '0'/'1')."""
    X = df[feature_cols].copy()
    for c in feature_cols:
        if c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype("object").where(X[c].notna(), np.nan)
            # Valeur manquante = étape non traversée (ex. P2 sautée) : catégorie explicite
            X[c] = X[c].map(lambda v: "Non_applicable" if pd.isna(v) else str(v))
    return X


def train_random_forest(
    df_tested: pd.DataFrame,
    target: pd.Series,
    feature_cols: list[str],
    n_iter: int = 12,
) -> dict[str, object]:
    """Entraîne un Random Forest (recherche aléatoire d'hyperparamètres, CV 4 plis),
    évalue sur un jeu de test tenu à l'écart et calcule l'importance par permutation."""
    X = _prepare_X(df_tested, feature_cols)
    y = target.astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    search = RandomizedSearchCV(
        _build_pipeline(feature_cols),
        param_distributions={
            "rf__n_estimators": [200, 400],
            "rf__max_depth": [4, 6, 8, 12],
            "rf__min_samples_leaf": [20, 50, 100],
            "rf__max_features": ["sqrt", 0.3, 0.5],
        },
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_tr, y_tr)
    pipe: Pipeline = search.best_estimator_

    # Évaluation stable : validation croisée répétée (5 plis x 3 répétitions) sur toutes les
    # pièces testées, comparée à une régression logistique (modèle de référence).
    cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rf_scores = cross_val_score(pipe, X, y, cv=cv_rep, scoring="roc_auc", n_jobs=1)
    baseline = Pipeline(
        [
            ("prep", _build_pipeline(feature_cols).named_steps["prep"]),
            ("lr", LogisticRegression(C=0.1, max_iter=2000)),
        ]
    )
    lr_scores = cross_val_score(baseline, X, y, cv=cv_rep, scoring="roc_auc", n_jobs=1)

    proba = pipe.predict_proba(X_te)[:, 1]
    auc = float(roc_auc_score(y_te, proba))
    pr_auc = float(average_precision_score(y_te, proba))
    fpr, tpr, _ = roc_curve(y_te, proba)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})

    # Lift par décile de risque prédit (10 = risque le plus élevé)
    ranks = pd.Series(proba).rank(method="first")
    decile = pd.qcut(ranks, 10, labels=False) + 1
    lift = (
        pd.DataFrame({"decile": decile.values, "y": y_te.values})
        .groupby("decile")
        .agg(n=("y", "size"), n_fail=("y", "sum"), fail_rate=("y", "mean"))
        .reset_index()
    )
    lift["share_of_failures"] = lift["n_fail"] / max(int(y_te.sum()), 1)
    top_decile_capture = float(lift.loc[lift["decile"] == 10, "share_of_failures"].iloc[0])

    # Importance par permutation (sur le jeu de test, baisse d'AUC)
    perm = permutation_importance(
        pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=1
    )
    imp = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": np.clip(perm.importances_mean, 0.0, None),
            "importance_std": perm.importances_std,
        }
    )
    total = imp["importance"].sum()
    imp["importance_share"] = imp["importance"] / total if total > 0 else 0.0
    imp["label"] = imp["feature"].map(LABELS_FR).fillna(imp["feature"])
    imp["family"] = imp["feature"].map(FEATURE_FAMILY).fillna("Autre")
    imp["model"] = "random_forest"
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)

    best = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    metrics = {
        "model": "random_forest",
        "roc_auc_test": auc,
        "pr_auc_test": pr_auc,
        "base_rate": float(y.mean()),
        "cv_roc_auc": float(search.best_score_),
        "cv_rep_auc_mean": float(rf_scores.mean()),
        "cv_rep_auc_std": float(rf_scores.std()),
        "baseline_logreg_auc": float(lr_scores.mean()),
        "top_decile_capture": top_decile_capture,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "best_params": best,
        "features": feature_cols,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return {"pipeline": pipe, "metrics": metrics, "importance": imp, "roc": roc_df, "lift": lift}


def save_model(pipe: Pipeline, metrics: dict[str, object], model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "rf_model.joblib"
    joblib.dump({"pipeline": pipe, "features": metrics["features"]}, path, compress=3)
    (model_dir / "model_card.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def load_model(model_dir: Path) -> dict[str, object] | None:
    path = model_dir / "rf_model.joblib"
    return joblib.load(path) if path.exists() else None


def predict_risk(model: dict[str, object], df: pd.DataFrame) -> np.ndarray:
    feats: list[str] = model["features"]  # type: ignore[assignment]
    pipe: Pipeline = model["pipeline"]  # type: ignore[assignment]
    return pipe.predict_proba(_prepare_X(df, feats))[:, 1]


def poka_yoke_share(df_tested: pd.DataFrame) -> float:
    return float((df_tested["Poka_Yoke_Active"] == 1).mean())


def simulate_scenario(
    model: dict[str, object],
    df_tested: pd.DataFrame,
    poka_yoke_target: float | None = None,
    visual_to_sensor_share: float = 0.0,
    seed: int = SEED,
) -> tuple[float, float]:
    """Scénario "et si ?" appliqué à toute la production testée.

    - poka_yoke_target : part cible (0-1) de pièces avec poka-yoke actif ;
    - visual_to_sensor_share : part (0-1) des contrôles visuels remplacés par un
      contrôle instrumenté (P2 : visuel opérateur -> contrôle dimensionnel ;
      P3 : visuel panneau -> capteurs de présence).

    Renvoie (taux de rebut prédit actuel, taux de rebut prédit du scénario).
    Les tirages aléatoires sont fixés (une pièce basculée à 20 % reste basculée à 50 %)."""
    base = float(predict_risk(model, df_tested).mean())
    sc = df_tested.copy()
    u = np.random.default_rng(seed).random((len(sc), 2))

    if poka_yoke_target is not None:
        s0 = poka_yoke_share(df_tested)
        if poka_yoke_target > s0 and s0 < 1:
            frac = (poka_yoke_target - s0) / (1 - s0)
            flip = (sc["Poka_Yoke_Active"].values == 0) & (u[:, 0] < frac)
            sc.loc[flip, "Poka_Yoke_Active"] = 1.0

    if visual_to_sensor_share > 0:
        m2 = (sc["Control_Type_P2"].values == "Visual_Operator") & (u[:, 0] < visual_to_sensor_share)
        m3 = (sc["Control_Type_P3"].values == "Visual_Board") & (u[:, 1] < visual_to_sensor_share)
        sc.loc[m2, "Control_Type_P2"] = "Dimensional_Check"
        sc.loc[m3, "Control_Type_P3"] = "Presence_Sensors"

    return base, float(predict_risk(model, sc).mean())
