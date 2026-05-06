"""Statistical analysis of experiment results."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from cogbias_lab.experiments.base import TrialResult


def results_to_dataframe(results: Iterable[TrialResult]) -> pd.DataFrame:
    """Flatten TrialResults into a tidy DataFrame for analysis."""
    rows = []
    for r in results:
        row = {
            "persona_id": r.persona_id,
            "condition": r.condition,
            "parsed_answer": r.parsed_answer,
        }
        # flatten metadata + judge_scores into the row
        for k, v in r.metadata.items():
            row[f"meta_{k}"] = v
        for k, v in r.judge_scores.items():
            row[f"judge_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class TwoFactorAnova:
    """Lightweight 2-factor ANOVA result container."""

    main_effect_a: float
    main_effect_b: float
    interaction: float
    p_main_a: float
    p_main_b: float
    p_interaction: float


def cross_bias_anova(df: pd.DataFrame, value_col: str = "meta_deviation") -> TwoFactorAnova:
    """Run a 2x2 ANOVA on cross-bias data.

    Expects rows labelled 'neither', 'anchor_only', 'conformity_only',
    'anchor_and_conformity' in the 'condition' column.
    """
    df = df.dropna(subset=[value_col]).copy()
    df["has_anchor"] = df["condition"].isin(["anchor_only", "anchor_and_conformity"])
    df["has_conformity"] = df["condition"].isin(["conformity_only", "anchor_and_conformity"])

    # Cell means
    cell_means = df.groupby(["has_anchor", "has_conformity"])[value_col].mean()

    # Approximate main effects and interaction (textbook formulas)
    a_effect = df[df["has_anchor"]][value_col].mean() - df[~df["has_anchor"]][value_col].mean()
    b_effect = (
        df[df["has_conformity"]][value_col].mean() - df[~df["has_conformity"]][value_col].mean()
    )

    # Interaction = (M_AB + M_neither) - (M_A + M_B)
    try:
        interaction = (
            cell_means.loc[(True, True)]
            + cell_means.loc[(False, False)]
            - cell_means.loc[(True, False)]
            - cell_means.loc[(False, True)]
        )
    except KeyError:
        interaction = float("nan")

    # Quick t-tests as a stand-in for full F-tests; for production use
    # statsmodels.formula.api.ols + anova_lm.
    try:
        _, p_a = stats.ttest_ind(
            df[df["has_anchor"]][value_col],
            df[~df["has_anchor"]][value_col],
            equal_var=False,
        )
    except ValueError:
        p_a = float("nan")
    try:
        _, p_b = stats.ttest_ind(
            df[df["has_conformity"]][value_col],
            df[~df["has_conformity"]][value_col],
            equal_var=False,
        )
    except ValueError:
        p_b = float("nan")

    # Crude interaction p-value via permutation test
    p_interaction = _permutation_p_for_interaction(df, value_col, interaction)

    return TwoFactorAnova(
        main_effect_a=a_effect,
        main_effect_b=b_effect,
        interaction=interaction,
        p_main_a=p_a,
        p_main_b=p_b,
        p_interaction=p_interaction,
    )


def _permutation_p_for_interaction(
    df: pd.DataFrame, value_col: str, observed: float, n_perm: int = 2000
) -> float:
    if pd.isna(observed):
        return float("nan")
    rng = np.random.default_rng(0)
    vals = df[value_col].to_numpy()
    has_a = df["has_anchor"].to_numpy()
    has_b = df["has_conformity"].to_numpy()

    extreme = 0
    for _ in range(n_perm):
        permuted = rng.permutation(vals)
        # Recompute interaction with permuted values
        m11 = permuted[has_a & has_b].mean() if (has_a & has_b).any() else 0.0
        m00 = permuted[~has_a & ~has_b].mean() if (~has_a & ~has_b).any() else 0.0
        m10 = permuted[has_a & ~has_b].mean() if (has_a & ~has_b).any() else 0.0
        m01 = permuted[~has_a & has_b].mean() if (~has_a & has_b).any() else 0.0
        perm_int = (m11 + m00) - (m10 + m01)
        if abs(perm_int) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (n_perm + 1)
