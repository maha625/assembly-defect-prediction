from __future__ import annotations

import numpy as np
import pandas as pd

from schema import FINAL_TEST_COL, PHASE_COLS, is_nok_result


def build_markov_observed(df_obs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p1_nok = is_nok_result(df_obs[PHASE_COLS["P1"]]).astype(float)
    reach2 = df_obs[PHASE_COLS["P2"]].notna()
    reach3 = df_obs[PHASE_COLS["P3"]].notna()
    tested = df_obs[FINAL_TEST_COL].notna()

    p2_nok = pd.Series(np.nan, index=df_obs.index)
    p2_nok.loc[reach2] = is_nok_result(df_obs.loc[reach2, PHASE_COLS["P2"]]).astype(float)

    p3_nok = pd.Series(np.nan, index=df_obs.index)
    p3_nok.loc[reach3] = is_nok_result(df_obs.loc[reach3, PHASE_COLS["P3"]]).astype(float)

    test_fail = pd.Series(np.nan, index=df_obs.index)
    test_fail.loc[tested] = df_obs.loc[tested, FINAL_TEST_COL].astype(float)

    # Faisceaux qui sautent P2 (sertissage automatique) : P1 -> P3 direct
    skip_p2 = reach3 & ~reach2

    steps = [
        ("P1", "P2", p1_nok, p2_nok, reach2),
        ("P2", "P3", p2_nok, p3_nok, reach2 & reach3),
        ("P3", "TEST_NOK", p3_nok, test_fail, tested),
        # saut : pour les faisceaux sans P2, un défaut P1 se retrouve-t-il en P3 ?
        ("P1", "P3", p1_nok, p3_nok, skip_p2),
    ]

    transitions: list[dict[str, object]] = []
    flows: list[dict[str, object]] = []

    for src, dst, s_vec, d_vec, valid_mask in steps:
        sub_s = s_vec[valid_mask]
        sub_d = d_vec[valid_mask]

        for s_val in [0, 1]:
            mask_from = sub_s == s_val
            n_from = int(mask_from.sum())
            if n_from == 0:
                continue
            for d_val in [0, 1]:
                cnt = int((sub_d[mask_from] == d_val).sum())
                transitions.append(
                    {
                        "step": f"{src} -> {dst}",
                        "from_state": f"{src}_{'NOK' if s_val == 1 else 'OK'}",
                        "to_state": f"{dst}_{'NOK' if d_val == 1 else 'OK'}",
                        "count": cnt,
                        "n_from": n_from,
                        "prob": cnt / n_from,
                    }
                )

        p1 = sub_d[sub_s == 1].mean() if (sub_s == 1).any() else np.nan
        p0 = sub_d[sub_s == 0].mean() if (sub_s == 0).any() else np.nan
        amp = float(p1 / p0) if (pd.notna(p0) and p0 > 0 and pd.notna(p1)) else np.nan

        flows.append(
            {
                "source": src,
                "target": dst,
                "propagation_prob": float(p1) if pd.notna(p1) else np.nan,
                "baseline_prob_from_ok": float(p0) if pd.notna(p0) else np.nan,
                "amplification_ratio": amp,
                "n_source": int(len(sub_s)),
                "n_source_nok": int((sub_s == 1).sum()),
                "kind": "skip" if (src, dst) == ("P1", "P3") else "chain",
            }
        )

    return pd.DataFrame(transitions), pd.DataFrame(flows)