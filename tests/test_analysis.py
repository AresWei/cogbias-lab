"""Tests for the analysis module."""

import pandas as pd

from cogbias_lab.analysis.stats import cross_bias_anova, results_to_dataframe
from cogbias_lab.experiments.base import TrialResult


def test_results_to_dataframe_flattens_metadata():
    results = [
        TrialResult(
            persona_id="p1",
            condition="control",
            raw_response="...",
            parsed_answer=42,
            judge_scores={"reasoning_quality": 3},
            metadata={"deviation": 0.1},
        ),
        TrialResult(
            persona_id="p2",
            condition="anchor_only",
            raw_response="...",
            parsed_answer=84,
            judge_scores={"reasoning_quality": 5},
            metadata={"deviation": 0.4},
        ),
    ]
    df = results_to_dataframe(results)
    assert "judge_reasoning_quality" in df.columns
    assert "meta_deviation" in df.columns
    assert len(df) == 2


def test_cross_bias_anova_detects_interaction():
    # Construct synthetic data with a known interaction
    rows = []
    for _ in range(20):
        rows.append({"condition": "neither", "meta_deviation": 0.05})
        rows.append({"condition": "anchor_only", "meta_deviation": 0.30})
        rows.append({"condition": "conformity_only", "meta_deviation": 0.30})
        # super-additive interaction
        rows.append({"condition": "anchor_and_conformity", "meta_deviation": 0.85})
    df = pd.DataFrame(rows)
    anova = cross_bias_anova(df)
    # Both main effects and the interaction should be positive
    assert anova.main_effect_a > 0
    assert anova.main_effect_b > 0
    assert anova.interaction > 0.1  # super-additive
    # And the interaction should be highly significant
    assert anova.p_interaction < 0.05
