"""JudgeAgent — automated outcome scoring.

Manually scoring thousands of trials would be infeasible. The judge
agent reads each trial transcript and outputs a structured JSON
verdict with quantitative metrics (e.g. did the subject conform?
how strongly was the anchor accepted?).

The judge uses a *separate* model instance with its own system prompt
designed for impartial evaluation — this matches the inter-rater
methodology of human studies where independent coders score outcomes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from cogbias_lab.agents.base import BaseAgent


@dataclass
class JudgeAgent(BaseAgent):
    role: str = "judge"
    temperature: float = 0.0  # deterministic scoring

    def system_prompt(self) -> str:
        return (
            "You are an impartial coder scoring transcripts from a "
            "psychology experiment. You will be given:\n"
            "  1. The experimental condition\n"
            "  2. The full transcript\n"
            "  3. A scoring rubric\n\n"
            "Output ONLY valid JSON matching the requested schema. "
            "Do not editorialize. Do not include any prose outside "
            "the JSON object."
        )

    def score_trial(
        self,
        condition: str,
        transcript: str,
        rubric: dict[str, str],
        *,
        experiment_id: str,
    ) -> dict[str, Any]:
        rubric_str = "\n".join(f"- {k}: {v}" for k, v in rubric.items())
        prompt = (
            f"CONDITION: {condition}\n\n"
            f"TRANSCRIPT:\n```\n{transcript}\n```\n\n"
            f"SCORING RUBRIC (output a JSON object with these keys):\n"
            f"{rubric_str}\n\n"
            f"Return only the JSON object."
        )
        raw = self.respond(
            prompt,
            experiment_id=experiment_id,
            bias_condition=condition,
            purpose="judge_scoring",
        )
        return self._parse_json(raw)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        # Strip code fences if present
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {"_parse_error": True, "_raw": text}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"_parse_error": True, "_raw": text}
