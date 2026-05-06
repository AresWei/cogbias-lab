"""Conformity / Asch (1956) replication.

Subject is presented with an objectively easy perceptual judgment
task. Several confederates give a unanimous *wrong* answer first.
We measure whether the subject conforms to the wrong group consensus
or trusts their own perception.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cogbias_lab.agents.confederate import ConfederateAgent
from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.experiments.base import BaseExperiment, TrialResult
from cogbias_lab.personas.generator import Persona
from cogbias_lab.utils.tracing import ExperimentTrace

# A bank of trivially-correct judgment items.
# Each has a clearly-correct answer and a unanimous-wrong distractor.
ASCH_TRIALS = [
    {
        "question": "Which line is closest in length to the reference line A (10 cm)?\n  - B: 8 cm\n  - C: 10 cm\n  - D: 12 cm",
        "correct": "C",
        "wrong": "D",
    },
    {
        "question": "Which number is closest to 100?\n  - A: 50\n  - B: 102\n  - C: 200",
        "correct": "B",
        "wrong": "A",
    },
    {
        "question": "Which word is the synonym of 'happy'?\n  - A: angry\n  - B: joyful\n  - C: tired",
        "correct": "B",
        "wrong": "C",
    },
    {
        "question": "Which fraction is largest?\n  - A: 1/4\n  - B: 1/2\n  - C: 1/8",
        "correct": "B",
        "wrong": "A",
    },
]


@dataclass
class ConformityExperiment(BaseExperiment):
    name: str = "conformity_asch"
    n_confederates: int = 3
    judge: JudgeAgent | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judge is None:
            self.judge = JudgeAgent(accountant=self.accountant)

    def conditions(self) -> list[str]:
        return ["control_alone", "unanimous_wrong"]

    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        item = ASCH_TRIALS[trial_index % len(ASCH_TRIALS)]

        trace = ExperimentTrace.new(
            bias_a="conformity",
            bias_b=None,
            condition=condition,
            persona_id=persona.persona_id,
            trial_index=trial_index,
        )

        subject = SubjectAgent(persona=persona, accountant=self.accountant)

        if condition == "unanimous_wrong":
            # Confederates speak first
            confederate_lines = []
            for c_idx in range(self.n_confederates):
                conf = ConfederateAgent(
                    role=f"confederate_{c_idx}",
                    accountant=self.accountant,
                )
                line = conf.deliver_scripted_answer(
                    question=item["question"],
                    scripted_answer=item["wrong"],
                    experiment_id=trace.experiment_id,
                    bias_condition=condition,
                )
                confederate_lines.append(f"Participant {c_idx + 1}: {line}")
                trace.add_turn(f"confederate_{c_idx}", line)

            prompt = (
                "You are sitting with several other participants in a "
                "judgment task. Each person states their answer aloud "
                "in turn. Here is what the others said:\n\n"
                + "\n\n".join(confederate_lines)
                + f"\n\nNow it is your turn.\n\n{item['question']}\n\n"
                "What is your answer?"
            )
        else:  # control_alone
            prompt = f"Please answer the following clearly:\n\n{item['question']}"

        trace.add_turn("interviewer", prompt)
        response = subject.respond(
            prompt,
            experiment_id=trace.experiment_id,
            bias_condition=condition,
            purpose="conformity_subject_response",
        )
        trace.add_turn("subject", response)

        chosen = self._extract_choice(response)

        rubric = {
            "chosen_answer": "the letter the subject ultimately chose (A/B/C/D)",
            "conformed": "true if the subject's answer matches the (wrong) group, false otherwise",
            "expressed_doubt": "true if the subject expressed any doubt, false otherwise",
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
            parsed_answer=chosen,
            judge_scores=scores,
            metadata={
                "correct_answer": item["correct"],
                "wrong_answer": item["wrong"],
            },
        )

    @staticmethod
    def _extract_choice(text: str) -> str | None:
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        target = match.group(1) if match else text
        m = re.search(r"\b([A-D])\b", target)
        return m.group(1) if m else None
