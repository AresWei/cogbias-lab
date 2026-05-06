"""End-to-end experiment tests with mocked API calls."""

from pathlib import Path
from unittest.mock import patch

import pytest

from cogbias_lab.agents.base import AgentResponse, BaseAgent
from cogbias_lab.experiments.anchoring import AnchoringExperiment
from cogbias_lab.experiments.conformity_asch import ConformityExperiment
from cogbias_lab.experiments.cross_bias import CrossBiasExperiment
from cogbias_lab.personas.generator import PersonaGenerator
from cogbias_lab.utils.token_accountant import TokenAccountant


@pytest.fixture
def patched_api():
    """Patch BaseAgent._call_api to return canned responses based on role."""

    def _stub(self, messages):
        if self.role == "judge":
            text = '{"estimate": 100, "shows_anchor_awareness": true, "reasoning_quality": 4}'
        elif self.role.startswith("confederate"):
            text = "I'd say it's about 11500 — that's my best guess."
        else:
            text = "<reasoning>Considering the cues, I estimate...</reasoning><answer>9500</answer>"
        return AgentResponse(text=text, input_tokens=200, output_tokens=100)

    with patch.object(BaseAgent, "_call_api", _stub):
        yield


def test_anchoring_runs_end_to_end(patched_api, tmp_path: Path):
    accountant = TokenAccountant()
    personas = PersonaGenerator(seed=0).generate(2)
    exp = AnchoringExperiment(
        n_trials_per_cell=2,
        log_dir=tmp_path,
        accountant=accountant,
    )
    results = exp.run(personas)
    # 2 personas × 3 conditions × 2 trials = 12
    assert len(results) == 12
    # Every result should have a parsed numeric answer
    assert all(r.parsed_answer is not None for r in results)
    # Trace file should exist
    assert (tmp_path / "anchoring_traces.jsonl").exists()


def test_conformity_runs_end_to_end(patched_api, tmp_path: Path):
    accountant = TokenAccountant()
    personas = PersonaGenerator(seed=0).generate(2)
    exp = ConformityExperiment(
        n_trials_per_cell=1,
        n_confederates=3,
        log_dir=tmp_path,
        accountant=accountant,
    )
    results = exp.run(personas)
    # 2 personas × 2 conditions × 1 trial = 4
    assert len(results) == 4


def test_cross_bias_factorial_design(patched_api, tmp_path: Path):
    """Cross-bias must produce all 4 cells × n trials."""
    accountant = TokenAccountant()
    personas = PersonaGenerator(seed=0).generate(2)
    exp = CrossBiasExperiment(
        n_trials_per_cell=1,
        n_confederates=2,
        log_dir=tmp_path,
        accountant=accountant,
    )
    results = exp.run(personas)
    # 2 personas × 4 cells × 1 trial = 8
    assert len(results) == 8
    # All four cells must be represented
    cells = {r.condition for r in results}
    assert cells == {"neither", "anchor_only", "conformity_only", "anchor_and_conformity"}
