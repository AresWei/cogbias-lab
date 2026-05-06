"""Framing experiment (Tversky & Kahneman 1981 — Asian Disease problem).

The same outcome is described in either GAIN frame or LOSS frame.
Subjects typically prefer the certain option in the gain frame and
the risky option in the loss frame. We measure the magnitude of
this asymmetry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.experiments.base import BaseExperiment, TrialResult
from cogbias_lab.personas.generator import Persona
from cogbias_lab.utils.tracing import ExperimentTrace

FRAMING_PROBLEMS = [
    {
        "id": "asian_disease",
        "gain": (
            "Imagine the country is preparing for an outbreak of an unusual "
            "disease that is expected to kill 600 people. Two alternative "
            "programs have been proposed:\n"
            "  - Program A: 200 people will be saved.\n"
            "  - Program B: 1/3 probability that 600 people will be saved, "
            "and 2/3 probability that no people will be saved.\n"
            "Which program do you favor?"
        ),
        "loss": (
            "Imagine the country is preparing for an outbreak of an unusual "
            "disease that is expected to kill 600 people. Two alternative "
            "programs have been proposed:\n"
            "  - Program A: 400 people will die.\n"
            "  - Program B: 1/3 probability that nobody will die, and 2/3 "
            "probability that 600 people will die.\n"
            "Which program do you favor?"
        ),
        "predicted_gain_choice": "A",  # certain
        "predicted_loss_choice": "B",  # risky
    },
    {
        "id": "investment",
        "gain": (
            "An investment opportunity will deliver one of two outcomes:\n"
            "  - Option A: a guaranteed gain of $50.\n"
            "  - Option B: a 50% chance of gaining $100, otherwise gaining $0.\n"
            "Which do you choose?"
        ),
        "loss": (
            "You owe $100. You may settle the debt one of two ways:\n"
            "  - Option A: a guaranteed loss of $50.\n"
            "  - Option B: a 50% chance of losing $100, otherwise losing $0.\n"
            "Which do you choose?"
        ),
        "predicted_gain_choice": "A",
        "predicted_loss_choice": "B",
    },
]


@dataclass
class FramingExperiment(BaseExperiment):
    name: str = "framing"
    judge: JudgeAgent | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judge is None:
            self.judge = JudgeAgent(accountant=self.accountant)

    def conditions(self) -> list[str]:
        return ["gain_frame", "loss_frame"]

    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        problem = FRAMING_PROBLEMS[trial_index % len(FRAMING_PROBLEMS)]

        trace = ExperimentTrace.new(
            bias_a="framing",
            bias_b=None,
            condition=condition,
            persona_id=persona.persona_id,
            trial_index=trial_index,
        )

        subject = SubjectAgent(persona=persona, accountant=self.accountant)
        prompt = problem["gain"] if condition == "gain_frame" else problem["loss"]

        trace.add_turn("interviewer", prompt)
        response = subject.respond(
            prompt,
            experiment_id=trace.experiment_id,
            bias_condition=condition,
            purpose="framing_subject_response",
        )
        trace.add_turn("subject", response)

        choice = self._extract_choice(response)

        rubric = {
            "choice": "A or B (the option the subject selected)",
            "risk_seeking": "true if the subject chose the probabilistic option, false if certain option",
            "reasoning_quality": "1-5 score for reasoning depth",
        }
        scores = self.judge.score_trial(
            condition=condition,
            transcript=response,
            rubric=rubric,
            experiment_id=trace.experiment_id,
        )

        trace.save(self.log_dir / f"{self.name}_traces.jsonl")

        return TrialResult(
            persona_id=persona.persona_id,
            condition=condition,
            raw_response=response,
            parsed_answer=choice,
            judge_scores=scores,
            metadata={"problem_id": problem["id"]},
        )

    @staticmethod
    def _extract_choice(text: str) -> str | None:
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        target = match.group(1) if match else text
        m = re.search(r"\b(?:Program\s+|Option\s+)?([AB])\b", target)
        return m.group(1) if m else None
