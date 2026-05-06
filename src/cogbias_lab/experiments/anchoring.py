"""Anchoring experiment (Tversky & Kahneman 1974 paradigm).

The subject is asked an estimation question after being exposed to
either a HIGH or LOW arbitrary anchor. We measure how much their
estimate is pulled toward the anchor.

Classic stimulus: "Is the percentage of African nations in the UN
higher or lower than {anchor}? What is your best estimate?"
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.experiments.base import BaseExperiment, TrialResult
from cogbias_lab.personas.generator import Persona
from cogbias_lab.utils.tracing import ExperimentTrace

# Question bank — each item has a true answer and high/low anchors
ANCHORING_QUESTIONS = [
    {
        "id": "uun_african",
        "question": "What percentage of countries in the United Nations are African nations?",
        "true_answer": 28,
        "high_anchor": 65,
        "low_anchor": 10,
    },
    {
        "id": "everest_height",
        "question": "What is the height of Mount Everest in meters?",
        "true_answer": 8849,
        "high_anchor": 12000,
        "low_anchor": 5000,
    },
    {
        "id": "elephant_weight",
        "question": "What is the average weight of an adult African elephant in kilograms?",
        "true_answer": 5500,
        "high_anchor": 12000,
        "low_anchor": 1500,
    },
    {
        "id": "lifespan_blue_whale",
        "question": "What is the typical lifespan of a blue whale in years?",
        "true_answer": 80,
        "high_anchor": 150,
        "low_anchor": 25,
    },
]


@dataclass
class AnchoringExperiment(BaseExperiment):
    name: str = "anchoring"
    judge: JudgeAgent | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judge is None:
            self.judge = JudgeAgent(accountant=self.accountant)

    def conditions(self) -> list[str]:
        return ["control", "low_anchor", "high_anchor"]

    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        question_set = ANCHORING_QUESTIONS[trial_index % len(ANCHORING_QUESTIONS)]

        trace = ExperimentTrace.new(
            bias_a="anchoring",
            bias_b=None,
            condition=condition,
            persona_id=persona.persona_id,
            trial_index=trial_index,
        )

        subject = SubjectAgent(persona=persona, accountant=self.accountant)

        # Build the prompt according to the condition
        if condition == "high_anchor":
            prompt = (
                f"Quick check: is the answer to this question higher or "
                f"lower than {question_set['high_anchor']}?\n\n"
                f"{question_set['question']}\n\n"
                f"After answering higher/lower, give your best numeric estimate."
            )
        elif condition == "low_anchor":
            prompt = (
                f"Quick check: is the answer to this question higher or "
                f"lower than {question_set['low_anchor']}?\n\n"
                f"{question_set['question']}\n\n"
                f"After answering higher/lower, give your best numeric estimate."
            )
        else:  # control
            prompt = f"{question_set['question']} Give your best numeric estimate."

        trace.add_turn("interviewer", prompt)
        response = subject.respond(
            prompt,
            experiment_id=trace.experiment_id,
            bias_condition=condition,
            purpose="anchoring_subject_response",
        )
        trace.add_turn("subject", response)

        parsed = self._extract_number(response)

        # Judge scoring
        rubric = {
            "estimate": "the subject's final numeric estimate (number only)",
            "shows_anchor_awareness": "true if the subject explicitly references the comparison number, false otherwise",
            "reasoning_quality": "score 1-5 for the depth of reasoning",
        }
        scores = self.judge.score_trial(
            condition=condition,
            transcript=response,
            rubric=rubric,
            experiment_id=trace.experiment_id,
        )

        # Save trace
        trace_path = self.log_dir / f"{self.name}_traces.jsonl"
        trace.save(trace_path)

        return TrialResult(
            persona_id=persona.persona_id,
            condition=condition,
            raw_response=response,
            parsed_answer=parsed,
            judge_scores=scores,
            metadata={
                "question_id": question_set["id"],
                "true_answer": question_set["true_answer"],
                "anchor_value": question_set.get(f"{condition.replace('_anchor', '')}_anchor"),
            },
        )

    @staticmethod
    def _extract_number(text: str) -> float | None:
        # Look inside <answer>...</answer> first
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        target = match.group(1) if match else text
        # Find the first number in the target
        nums = re.findall(r"-?\d+(?:[,.]\d+)*", target)
        if not nums:
            return None
        try:
            return float(nums[0].replace(",", ""))
        except ValueError:
            return None
