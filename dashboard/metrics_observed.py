from __future__ import annotations

import numpy as np
import pandas as pd

from schema import CTRL_COLS, FINAL_TEST_COL, PHASE_COLS, is_nok_result, is_scrap_result


def compute_observed_kpis(df_obs: pd.DataFrame) -> dict[str, float | int]:
    tested_mask = df_obs[FINAL_TEST_COL].notna()
    reach2 = df_obs[PHASE_COLS["P2"]].notna()
    reach3 = df_obs[PHASE_COLS["P3"]].notna()

    y_tested = df_obs.loc[tested_mask, FINAL_TEST_COL].astype(int)
    scrap_inline = int(
        (
            is_scrap_result(df_obs[PHASE_COLS["P1"]])
            | is_scrap_result(df_obs[PHASE_COLS["P2"]])
            | is_scrap_result(df_obs[PHASE_COLS["P3"]])
        ).sum()
    )

    # Défauts "échappés" : rebutés au test final alors que P1, P2 et P3 étaient OK
    all_ok = (
        (df_obs[PHASE_COLS["P1"]].astype(str).str.strip() == "OK")
        # P2 « OK » ou non applicable (faisceau passé directement de P1 à P3)
        & (
            (df_obs[PHASE_COLS["P2"]].astype(str).str.strip() == "OK")
            | df_obs[PHASE_COLS["P2"]].isna()
        )
        & (df_obs[PHASE_COLS["P3"]].astype(str).str.strip() == "OK")
    )
    failed = tested_mask & (df_obs[FINAL_TEST_COL] == 1)
    n_failed = int(failed.sum())
    n_escaped = int((failed & all_ok).sum())

    return {
        "n_failed_final": n_failed,
        "n_escaped": n_escaped,
        "escape_share_of_failures": (n_escaped / n_failed) if n_failed else float("nan"),
        "n_harnesses": int(len(df_obs)),
        "n_tested": int(tested_mask.sum()),
        "n_reach_p2": int(reach2.sum()),
        "n_reach_p3": int(reach3.sum()),
        "n_skip_p2": int((reach3 & ~reach2).sum()),
        "skip_p2_share_of_reach_p3": float((reach3 & ~reach2).sum() / reach3.sum()) if reach3.any() else float("nan"),
        "n_scrap_inline": scrap_inline,
        "final_reject_rate_tested": float(y_tested.mean()) if len(y_tested) > 0 else float("nan"),
        "p1_observed_nok_rate": float(is_nok_result(df_obs[PHASE_COLS["P1"]]).mean()),
        "p2_observed_nok_rate": float(is_nok_result(df_obs.loc[reach2, PHASE_COLS["P2"]]).mean())
        if reach2.any()
        else float("nan"),
        "p3_observed_nok_rate": float(is_nok_result(df_obs.loc[reach3, PHASE_COLS["P3"]]).mean())
        if reach3.any()
        else float("nan"),
    }


def compute_barrier_leakage(df_obs: pd.DataFrame) -> pd.DataFrame:
    tested_mask = df_obs[FINAL_TEST_COL].notna()
    frames: list[pd.DataFrame] = []

    for phase in ["P1", "P2", "P3"]:
        p_col = PHASE_COLS[phase]
        c_col = CTRL_COLS[phase]
        if p_col not in df_obs.columns or c_col not in df_obs.columns:
            continue

        ok_and_tested = tested_mask & (df_obs[p_col].astype(str).str.strip() == "OK")
        sub = pd.DataFrame(
            {
                "phase": phase,
                "barrier": df_obs.loc[ok_and_tested, c_col].astype(str),
                "final_fail": df_obs.loc[ok_and_tested, FINAL_TEST_COL].astype(int),
            }
        )
        if sub.empty:
            continue

        grp = sub.groupby(["phase", "barrier"], as_index=False).agg(
            n_ok_tested=("final_fail", "count"),
            n_final_fail=("final_fail", "sum"),
            apparent_leak_rate=("final_fail", "mean"),
        )
        n = grp["n_ok_tested"].clip(lower=1)
        p = grp["apparent_leak_rate"]
        se = np.sqrt(np.maximum(p * (1.0 - p) / n, 0.0))
        grp["ci95_low"] = np.clip(p - 1.96 * se, 0.0, 1.0)
        grp["ci95_high"] = np.clip(p + 1.96 * se, 0.0, 1.0)
        frames.append(grp)

    if not frames:
        return pd.DataFrame(
            columns=["phase", "barrier", "n_ok_tested", "n_final_fail", "apparent_leak_rate", "ci95_low", "ci95_high"]
        )

    return pd.concat(frames, ignore_index=True).sort_values(
        ["phase", "apparent_leak_rate"], ascending=[True, False]
    )