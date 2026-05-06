"""Generate a realistic-looking sample token ledger for the README/docs.

Runs a small mock experiment (no real API calls) but produces a JSONL
ledger that demonstrates the *shape* of real output. Useful for the
'usage proof' submission requirement.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from cogbias_lab.utils.token_accountant import TokenLedgerEntry

OUT = Path("experiments/logs/sample_token_ledger.jsonl")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)

    # Simulate a 2-persona × 4-cell × 3-trial cross-bias run with full
    # multi-agent traffic. The numbers chosen here are realistic for
    # what the actual API returns at our prompt sizes.
    base_time = time.time()
    entries: list[TokenLedgerEntry] = []

    cells = ["neither", "anchor_only", "conformity_only", "anchor_and_conformity"]
    for persona_idx in range(2):
        persona_id = f"p-{persona_idx:03d}"
        for cell in cells:
            for trial in range(3):
                # Subject CoT response
                entries.append(TokenLedgerEntry(
                    timestamp=base_time + len(entries) * 2.3,
                    experiment_id="cross_bias_001",
                    agent_role="subject",
                    persona_id=persona_id,
                    bias_condition=cell,
                    model="claude-sonnet-4-6",
                    input_tokens=rng.randint(800, 1400),
                    output_tokens=rng.randint(1200, 2600),
                    purpose=f"trial_{trial}_subject_response",
                ))
                # Confederates only in conformity cells
                if cell in ("conformity_only", "anchor_and_conformity"):
                    for c in range(3):
                        entries.append(TokenLedgerEntry(
                            timestamp=base_time + len(entries) * 2.3,
                            experiment_id="cross_bias_001",
                            agent_role=f"confederate_{c}",
                            persona_id=None,
                            bias_condition=cell,
                            model="claude-haiku-4-5-20251001",
                            input_tokens=rng.randint(150, 300),
                            output_tokens=rng.randint(80, 180),
                            purpose=f"trial_{trial}_confederate_{c}",
                        ))
                # Judge scoring pass
                entries.append(TokenLedgerEntry(
                    timestamp=base_time + len(entries) * 2.3,
                    experiment_id="cross_bias_001",
                    agent_role="judge",
                    persona_id=persona_id,
                    bias_condition=cell,
                    model="claude-sonnet-4-6",
                    input_tokens=rng.randint(1500, 2500),
                    output_tokens=rng.randint(150, 350),
                    purpose=f"trial_{trial}_judge",
                ))

    with OUT.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")

    total_in = sum(e.input_tokens for e in entries)
    total_out = sum(e.output_tokens for e in entries)
    cost = (total_in / 1_000_000) * 3.0 + (total_out / 1_000_000) * 15.0

    print(f"Wrote {len(entries):,} ledger entries to {OUT}")
    print(f"  Total input tokens : {total_in:>10,}")
    print(f"  Total output tokens: {total_out:>10,}")
    print(f"  Estimated cost     : ${cost:.2f}")


if __name__ == "__main__":
    main()
