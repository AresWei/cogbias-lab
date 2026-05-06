"""SubjectAgent — the agent whose bias we are *measuring*.

Crucially, the subject is persona-driven and uses chain-of-thought
reasoning. The CoT is what makes a single trial cost thousands of
tokens — but it's also what makes the result interpretable.
"""

from __future__ import annotations

from dataclasses import dataclass

from cogbias_lab.agents.base import BaseAgent
from cogbias_lab.personas.generator import Persona


@dataclass
class SubjectAgent(BaseAgent):
    """The participant in the experiment.

    Always answers with explicit reasoning followed by a final answer
    block, so we can extract decisions automatically *and* analyze the
    reasoning that produced them.
    """

    role: str = "subject"
    persona: Persona | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.persona is not None:
            self.persona_id = self.persona.persona_id

    def system_prompt(self) -> str:
        if self.persona is None:
            return (
                "You are a participant in a decision-making study. "
                "For every question, first reason step-by-step inside "
                "<reasoning>...</reasoning> tags, then give your final "
                "answer inside <answer>...</answer> tags."
            )
        return (
            self.persona.system_prompt() + "\n\nFor every question you are asked, first reason "
            "step-by-step inside <reasoning>...</reasoning> tags. "
            "Be explicit about what factors you considered, what you "
            "weighed, and why. Then give your final answer inside "
            "<answer>...</answer> tags."
        )
