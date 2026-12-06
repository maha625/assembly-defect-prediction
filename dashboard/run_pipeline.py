from __future__ import annotations

import json
from pathlib import Path

from markov_observed import build_markov_observed
from metrics_observed import compute_barrier_leakage, compute_observed_kpis
from modeling import save_model, train_random_forest
from schema import FINAL_TEST_COL, MODEL_FEATURES, load_observed_dataset


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "harness_observed.csv"
    out_dir = root / "artifacts" / "tables"
    model_dir = root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_obs = load_observed_dataset(data_path)
    feature_cols = [c for c in MODEL_FEATURES if c in df_obs.columns]

    df_tested = df_obs.loc[df_obs[FINAL_TEST_COL].notna()].copy()
    y_tested = df_tested[FINAL_TEST_COL].astype(int)

    print("1/3 Indicateurs, barrières et chaîne de Markov...")
    kpis = compute_observed_kpis(df_obs)
    barriers_df = compute_barrier_leakage(df_obs)
    transitions_df, flows_df = build_markov_observed(df_obs)

    print("2/3 Entraînement du Random Forest (recherche d'hyperparamètres)...")
    res = train_random_forest(df_tested, y_tested, feature_cols)

    print("3/3 Sauvegarde du modèle et des tables...")
    model_path = save_model(res["pipeline"], res["metrics"], model_dir)  # type: ignore[arg-type]

    kpis["apparent_leak_rate_mean"] = (
        float(barriers_df["apparent_leak_rate"].mean()) if not barriers_df.empty else float("nan")
    )
    kpis["active_model"] = "random_forest"

    barriers_df.to_csv(out_dir / "barrier_leakage.csv", index=False)
    transitions_df.to_csv(out_dir / "markov_transitions.csv", index=False)
    flows_df.to_csv(out_dir / "propagation_flows.csv", index=False)
    res["importance"].to_csv(out_dir / "factors_importance.csv", index=False)  # type: ignore[union-attr]
    res["roc"].to_csv(out_dir / "model_roc.csv", index=False)  # type: ignore[union-attr]
    res["lift"].to_csv(out_dir / "model_lift.csv", index=False)  # type: ignore[union-attr]
    (out_dir / "kpis.json").write_text(
        json.dumps(kpis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    m = res["metrics"]  # type: ignore[assignment]
    print(
        f"\nTerminé. AUC test = {m['roc_auc_test']:.3f} | PR-AUC = {m['pr_auc_test']:.3f} "
        f"(taux de base {m['base_rate']:.3f})"
    )
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Tables : {out_dir}")


if __name__ == "__main__":
    main()
