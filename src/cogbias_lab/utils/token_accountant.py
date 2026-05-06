"""Token accounting — every API call is logged with full context.

This is intentionally meticulous: we want to be able to *prove* exactly
where every token went, both for reproducibility and for budget management.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock


@dataclass
class TokenLedgerEntry:
    """A single billable API call."""

    timestamp: float
    experiment_id: str
    agent_role: str  # e.g. "subject", "confederate_1", "judge"
    persona_id: str | None
    bias_condition: str  # e.g. "anchoring_high", "control"
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    purpose: str = ""  # human-readable: "round_1_initial_judgment"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        """Rough cost estimate (Sonnet pricing as default)."""
        # Sonnet 4.6 pricing as of 2026: $3/MTok input, $15/MTok output
        return (self.input_tokens / 1_000_000) * 3.0 + (self.output_tokens / 1_000_000) * 15.0


class TokenAccountant:
    """Thread-safe ledger of all API calls in an experiment run."""

    def __init__(self, log_path: Path | None = None):
        self._entries: list[TokenLedgerEntry] = []
        self._lock = Lock()
        self._log_path = log_path
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Touch the file so subsequent appends always succeed
            log_path.touch(exist_ok=True)

    def record(self, entry: TokenLedgerEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            if self._log_path:
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    @property
    def total_tokens(self) -> int:
        return sum(e.total_tokens for e in self._entries)

    @property
    def total_cost_usd(self) -> float:
        return sum(e.estimated_cost_usd for e in self._entries)

    def summary_by(self, key: str) -> dict[str, dict]:
        """Aggregate by a field name (e.g. 'agent_role', 'bias_condition')."""
        out: dict[str, dict] = {}
        for e in self._entries:
            k = getattr(e, key, "unknown")
            if k not in out:
                out[k] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            out[k]["calls"] += 1
            out[k]["input_tokens"] += e.input_tokens
            out[k]["output_tokens"] += e.output_tokens
            out[k]["cost_usd"] += e.estimated_cost_usd
        return out

    def report(self) -> str:
        """Pretty-print summary for logs/CI output."""
        lines = [
            "=" * 60,
            f"TOKEN LEDGER — {len(self._entries)} calls",
            f"Total tokens   : {self.total_tokens:>12,}",
            f"Estimated cost : ${self.total_cost_usd:>11.2f}",
            "=" * 60,
            "By agent role:",
        ]
        for role, stats in self.summary_by("agent_role").items():
            lines.append(
                f"  {role:<20} {stats['calls']:>4} calls  "
                f"{stats['input_tokens'] + stats['output_tokens']:>10,} tok  "
                f"${stats['cost_usd']:.2f}"
            )
        return "\n".join(lines)


# Module-level singleton for convenience
_default_accountant: TokenAccountant | None = None


def get_default_accountant() -> TokenAccountant:
    global _default_accountant
    if _default_accountant is None:
        _default_accountant = TokenAccountant(log_path=Path("experiments/logs/token_ledger.jsonl"))
    return _default_accountant


def set_default_accountant(accountant: TokenAccountant) -> None:
    global _default_accountant
    _default_accountant = accountant
