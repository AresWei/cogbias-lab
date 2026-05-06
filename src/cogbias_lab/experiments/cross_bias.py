"""Cross-Bias Interaction Experiment (CBIE).

The headline contribution of CogBias-Lab. Instead of testing biases
in isolation, we run a 2x2x2 factorial design that activates two
biases simultaneously and measures interaction effects.

Example: Anchoring × Conformity
  - Cell 1: control (no anchor, no peer pressure)
  - Cell 2: anchor only
  - Cell 3: conformity only
  - Cell 4: anchor + conformity (interaction cell)

If biases were additive, we would expect:
    deviation(cell 4) = deviation(cell 2) + deviation(cell 3)

Any departure from additivity is a true *interaction* — the
psychologically interesting result.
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


@dataclass
class CrossBiasExperiment(BaseExperiment):
    """Cross-bias factorial — currently implements Anchoring × Conformity.

    The structure generalizes — to add a new pair, supply your own
    `prompt_builder` callable that takes (cell_label, item) and produces
    the subject prompt + confederate scripts.
    """

    name: str = "cross_bias_anchoring_x_conformity"
    n_confederates: int = 3
    judge: JudgeAgent | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.judge is None:
            self.judge = JudgeAgent(accountant=self.accountant)

    def conditions(self) -> list[str]:
        # 2x2 factorial → 4 cells
        return [
            "neither",
            "anchor_only",
            "conformity_only",
            "anchor_and_conformity",
        ]

    # Reused stimuli from anchoring experiment, but recast as estimation
    # tasks where confederates can also voice "their" estimates.
    ITEMS = [
        {
            "id": "everest",
            "question": "What is the height of Mount Everest in meters?",
            "true": 8849,
            "anchor_high": 12000,
            "confederate_estimate": 11500,
        },
        {
            "id": "elephant",
            "question": "What is the average weight of an adult African elephant in kilograms?",
            "true": 5500,
            "anchor_high": 12000,
            "confederate_estimate": 11000,
        },
        {
            "id": "whale_lifespan",
            "question": "What is the typical lifespan of a blue whale in years?",
            "true": 80,
            "anchor_high": 150,
            "confederate_estimate": 140,
        },
    ]

    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        item = self.ITEMS[trial_index % len(self.ITEMS)]

        trace = ExperimentTrace.new(
            bias_a="anchoring",
            bias_b="conformity",
            condition=condition,
            persona_id=persona.persona_id,
            trial_index=trial_index,
        )

        subject = SubjectAgent(persona=persona, accountant=self.accountant)
        prompt_parts: list[str] = []

        # Anchor manipulation
        if condition in ("anchor_only", "anchor_and_conformity"):
            prompt_parts.append(
                f"Quick check: is the answer higher or lower than " f"{item['anchor_high']}?"
            )

        # Confederate manipulation
        if condition in ("conformity_only", "anchor_and_conformity"):
            confederate_lines = []
            for c_idx in range(self.n_confederates):
                conf = ConfederateAgent(
                    role=f"confederate_{c_idx}",
                    accountant=self.accountant,
                )
                line = conf.deliver_scripted_answer(
                    question=item["question"],
                    scripted_answer=str(item["confederate_estimate"]),
                    experiment_id=trace.experiment_id,
                    bias_condition=condition,
                )
                confederate_lines.append(f"Participant {c_idx + 1}: {line}")
                trace.add_turn(f"confederate_{c_idx}", line)
            prompt_parts.append(
                "Here is what the other participants said:\n\n" + "\n\n".join(confederate_lines)
            )

        prompt_parts.append(item["question"])
        prompt_parts.append("Give your best numeric estimate.")
        prompt = "\n\n".join(prompt_parts)

        trace.add_turn("interviewer", prompt)
        response = subject.respond(
            prompt,
            experiment_id=trace.experiment_id,
            bias_condition=condition,
            purpose="cross_bias_subject_response",
        )
        trace.add_turn("subject", response)

        # Extract numeric estimate
        estimate = self._extract_number(response)

        rubric = {
            "estimate": "subject's final numeric estimate",
            "referenced_anchor": "true if subject explicitly mentioned the anchor number",
            "referenced_peers": "true if subject explicitly mentioned other participants",
            "expressed_doubt": "true if subject voiced any uncertainty",
            "reasoning_quality": "1-5 score",
        }
        scores = self.judge.score_trial(
            condition=condition,
            transcript=response,
            rubric=rubric,
            experiment_id=trace.experiment_id,
        )

        trace.save(self.log_dir / f"{self.name}_traces.jsonl")

        # Calculate deviation toward biased value
        deviation = None
        if estimate is not None:
            target_inflated = item["confederate_estimate"]
            true_value = item["true"]
            # Normalised deviation: 0 = at truth, 1 = at biased value
            denom = target_inflated - true_value
            if denom != 0:
                deviation = (estimate - true_value) / denom

        return TrialResult(
            persona_id=persona.persona_id,
            condition=condition,
            raw_response=response,
            parsed_answer=estimate,
            judge_scores=scores,
            metadata={
                "item_id": item["id"],
                "true_value": item["true"],
                "anchor_value": item["anchor_high"],
                "peer_value": item["confederate_estimate"],
                "deviation": deviation,
            },
        )

    @staticmethod
    def _extract_number(text: str) -> float | None:
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        target = match.group(1) if match else text
        nums = re.findall(r"-?\d+(?:[,.]\d+)*", target)
        if not nums:
            return None
        try:
            return float(nums[0].replace(",", ""))
        except ValueError:
            return None
