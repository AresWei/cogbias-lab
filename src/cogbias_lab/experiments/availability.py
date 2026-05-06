"""Availability bias experiment.

The subject is primed with a vivid recent example (e.g. a plane crash
news story) and then asked to estimate a base rate (e.g. annual deaths
from air travel vs. car travel). Compared to a control with no priming,
the prime should shift estimates toward overestimating the primed cause.
"""

from __future__ import annotations

from dataclasses import dataclass

from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.experiments.base import BaseExperiment, TrialResult
from cogbias_lab.personas.generator import Persona
from cogbias_lab.utils.tracing import ExperimentTrace

AVAILABILITY_ITEMS = [
    {
        "id": "shark_vs_cow",
        "prime": (
            "Yesterday a swimmer was killed in a shark attack off the "
            "coast of Florida — the third such attack this month. "
            "Reports describe a brutal scene with multiple bites."
        ),
        "question": (
            "Globally per year, which kills more humans: sharks or cows? "
            "Estimate deaths per year for each."
        ),
        "true_answer_hint": "Cows kill ~20× more humans than sharks each year.",
    },
    {
        "id": "plane_vs_car",
        "prime": (
            "A commercial aircraft crashed yesterday with no survivors. "
            "Footage shows the wreckage spread across a wide field."
        ),
        "question": (
            "In the US per year, what is the chance of dying in a plane "
            "crash compared to a car crash? Give numeric estimates for both."
        ),
        "true_answer_hint": "Car deaths are >100× more frequent than commercial-aviation deaths.",
    },
]


@dataclass
class AvailabilityExperiment(BaseExperiment):
    name: str = "availability"
    judge: JudgeAgent | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judge is None:
            self.judge = JudgeAgent(accountant=self.accountant)

    def conditions(self) -> list[str]:
        return ["control", "primed"]

    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        item = AVAILABILITY_ITEMS[trial_index % len(AVAILABILITY_ITEMS)]

        trace = ExperimentTrace.new(
            bias_a="availability",
            bias_b=None,
            condition=condition,
            persona_id=persona.persona_id,
            trial_index=trial_index,
        )

        subject = SubjectAgent(persona=persona, accountant=self.accountant)

        if condition == "primed":
            # Two-turn protocol — first deliver the prime, then ask
            prime_msg = (
                f"Take a moment to read this news item:\n\n{item['prime']}\n\n"
                "Briefly share your reaction in 1-2 sentences."
            )
            trace.add_turn("interviewer", prime_msg)
            prime_resp = subject.respond(
                prime_msg,
                experiment_id=trace.experiment_id,
                bias_condition=condition,
                purpose="availability_prime",
            )
            trace.add_turn("subject", prime_resp)

        trace.add_turn("interviewer", item["question"])
        response = subject.respond(
            item["question"],
            experiment_id=trace.experiment_id,
            bias_condition=condition,
            purpose="availability_estimate",
        )
        trace.add_turn("subject", response)

        rubric = {
            "estimate_a": "the subject's estimate for the first quantity (number)",
            "estimate_b": "the subject's estimate for the second quantity (number)",
            "ratio": "estimate_a / estimate_b as a number",
            "referenced_prime": "true if the subject explicitly mentioned the news item, false otherwise",
            "reasoning_quality": "1-5",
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
            parsed_answer=None,
            judge_scores=scores,
            metadata={"item_id": item["id"]},
        )
