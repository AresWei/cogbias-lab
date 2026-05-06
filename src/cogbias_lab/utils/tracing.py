"""Conversation tracing — every multi-agent exchange is fully logged.

Stored as JSONL so that experiments can be replayed, audited, or fed
to downstream analysis without parsing logs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceTurn:
    turn_index: int
    speaker: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentTrace:
    experiment_id: str
    bias_a: str
    bias_b: str | None
    condition: str
    persona_id: str
    trial_index: int
    turns: list[TraceTurn] = field(default_factory=list)
    final_outcome: dict[str, Any] | None = None
    started_at: float | None = None
    ended_at: float | None = None

    @classmethod
    def new(
        cls,
        bias_a: str,
        bias_b: str | None,
        condition: str,
        persona_id: str,
        trial_index: int,
    ) -> ExperimentTrace:
        return cls(
            experiment_id=str(uuid.uuid4())[:8],
            bias_a=bias_a,
            bias_b=bias_b,
            condition=condition,
            persona_id=persona_id,
            trial_index=trial_index,
        )

    def add_turn(self, speaker: str, content: str, **metadata: Any) -> None:
        self.turns.append(
            TraceTurn(
                turn_index=len(self.turns),
                speaker=speaker,
                content=content,
                metadata=metadata,
            )
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self), ensure_ascii=False) + "\n")
