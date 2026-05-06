"""Experiment base — common scaffolding for all bias studies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cogbias_lab.personas.generator import Persona
from cogbias_lab.utils.token_accountant import TokenAccountant, get_default_accountant


@dataclass
class TrialResult:
    """A single trial outcome."""

    persona_id: str
    condition: str
    raw_response: str
    parsed_answer: Any | None
    judge_scores: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BaseExperiment(ABC):
    """Base class — handles the common loop:
    - iterate over personas
    - iterate over conditions
    - iterate over trials
    - record traces and judge scores
    """

    name: str
    n_trials_per_cell: int = 5
    accountant: TokenAccountant | None = None
    log_dir: Path = field(default_factory=lambda: Path("experiments/logs"))

    def __post_init__(self) -> None:
        if self.accountant is None:
            self.accountant = get_default_accountant()
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def conditions(self) -> list[str]:
        """List of condition labels for this experiment."""

    @abstractmethod
    def run_trial(
        self,
        persona: Persona,
        condition: str,
        trial_index: int,
    ) -> TrialResult:
        """Run a single trial. Implementations should populate a trace."""

    def run(self, personas: list[Persona]) -> list[TrialResult]:
        results: list[TrialResult] = []
        for persona in personas:
            for condition in self.conditions():
                for trial_idx in range(self.n_trials_per_cell):
                    res = self.run_trial(persona, condition, trial_idx)
                    results.append(res)
        return results
