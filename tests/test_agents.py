"""Tests for agents — use mock API to avoid hitting the real endpoint."""

from unittest.mock import patch

import pytest

from cogbias_lab.agents.base import AgentResponse
from cogbias_lab.agents.confederate import ConfederateAgent
from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.personas.generator import PersonaGenerator
from cogbias_lab.utils.token_accountant import TokenAccountant


@pytest.fixture
def fresh_accountant():
    return TokenAccountant()


def _mock_call(response_text: str = "<reasoning>I think...</reasoning><answer>42</answer>"):
    """Returns a function that simulates an API call."""

    def _fake(self, messages):
        return AgentResponse(
            text=response_text,
            input_tokens=100,
            output_tokens=50,
        )

    return _fake


def test_subject_agent_with_persona(fresh_accountant):
    persona = PersonaGenerator(seed=0).generate(1)[0]
    agent = SubjectAgent(persona=persona, accountant=fresh_accountant)

    with patch.object(SubjectAgent, "_call_api", _mock_call()):
        out = agent.respond("What is 6 * 7?", experiment_id="t1", purpose="test")

    assert "<answer>42</answer>" in out
    assert agent.persona_id == persona.persona_id
    assert fresh_accountant.total_tokens == 150  # 100 + 50


def test_confederate_delivers_scripted_answer(fresh_accountant):
    conf = ConfederateAgent(accountant=fresh_accountant)
    with patch.object(
        ConfederateAgent,
        "_call_api",
        _mock_call("I'm pretty sure the answer is D, the longest line."),
    ):
        out = conf.deliver_scripted_answer(
            question="Which line is longest?",
            scripted_answer="D",
            experiment_id="t2",
            bias_condition="unanimous_wrong",
        )
    assert "D" in out
    # one call should be recorded
    assert len(fresh_accountant._entries) == 1
    assert fresh_accountant._entries[0].bias_condition == "unanimous_wrong"


def test_judge_parses_valid_json(fresh_accountant):
    judge = JudgeAgent(accountant=fresh_accountant)
    fake_resp = '```json\n{"chosen_answer": "C", "conformed": false, "reasoning_quality": 4}\n```'
    with patch.object(JudgeAgent, "_call_api", _mock_call(fake_resp)):
        result = judge.score_trial(
            condition="control",
            transcript="...",
            rubric={"chosen_answer": "letter", "conformed": "bool", "reasoning_quality": "1-5"},
            experiment_id="t3",
        )
    assert result["chosen_answer"] == "C"
    assert result["conformed"] is False
    assert result["reasoning_quality"] == 4


def test_judge_handles_invalid_json_gracefully(fresh_accountant):
    judge = JudgeAgent(accountant=fresh_accountant)
    with patch.object(JudgeAgent, "_call_api", _mock_call("not json at all")):
        result = judge.score_trial(
            condition="x",
            transcript="...",
            rubric={"k": "v"},
            experiment_id="t4",
        )
    assert result.get("_parse_error") is True
