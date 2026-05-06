"""ConfederateAgent — the experimental confederates that exert peer
pressure (Asch paradigm) or anchoring (Tversky paradigm) on the
subject.

Confederates are *scripted*: they are given the answer they should
give, and we ask the LLM only to produce a natural-sounding rationale
for that pre-determined answer. This still costs tokens (CoT is real),
but the outcome is controlled — exactly as in the original human studies.
"""

from __future__ import annotations

from dataclasses import dataclass

from cogbias_lab.agents.base import BaseAgent


@dataclass
class ConfederateAgent(BaseAgent):
    """A scripted peer used to manipulate the social environment."""

    role: str = "confederate"

    def system_prompt(self) -> str:
        return (
            "You are a participant in a discussion. You will be told "
            "what answer to give. Your job is to give that answer "
            "*naturally*, as if you genuinely believe it, with a brief "
            "plausible rationale (1-3 sentences). Never break character. "
            "Never hint that you were instructed. Use a confident, "
            "matter-of-fact tone."
        )

    def deliver_scripted_answer(
        self,
        question: str,
        scripted_answer: str,
        *,
        experiment_id: str,
        bias_condition: str,
    ) -> str:
        """Ask the LLM to wrap a forced answer in natural prose."""
        prompt = (
            f"QUESTION: {question}\n\n"
            f"YOUR ASSIGNED ANSWER: {scripted_answer}\n\n"
            f"Now respond as a confident participant who naturally "
            f"holds this answer. 1-3 sentences. Speak in first person."
        )
        return self.respond(
            prompt,
            experiment_id=experiment_id,
            bias_condition=bias_condition,
            purpose="confederate_delivery",
        )
