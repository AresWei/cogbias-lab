"""Command-line entry point for running experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

from cogbias_lab.experiments.anchoring import AnchoringExperiment
from cogbias_lab.experiments.availability import AvailabilityExperiment
from cogbias_lab.experiments.conformity_asch import ConformityExperiment
from cogbias_lab.experiments.cross_bias import CrossBiasExperiment
from cogbias_lab.experiments.framing import FramingExperiment
from cogbias_lab.personas.generator import PersonaGenerator
from cogbias_lab.utils.token_accountant import TokenAccountant, set_default_accountant

console = Console()

EXPERIMENTS = {
    "anchoring": AnchoringExperiment,
    "conformity": ConformityExperiment,
    "framing": FramingExperiment,
    "availability": AvailabilityExperiment,
    "cross_bias": CrossBiasExperiment,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cogbias")
    parser.add_argument(
        "experiment",
        choices=sorted(EXPERIMENTS.keys()),
        help="Which experiment to run",
    )
    parser.add_argument("--n-personas", type=int, default=5)
    parser.add_argument("--n-trials-per-cell", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("experiments/logs"),
    )
    args = parser.parse_args(argv)

    console.rule(f"[bold cyan]CogBias-Lab — {args.experiment}")

    # Wire up the accountant
    log_path = args.log_dir / f"{args.experiment}_token_ledger.jsonl"
    accountant = TokenAccountant(log_path=log_path)
    set_default_accountant(accountant)

    # Generate personas
    pg = PersonaGenerator(seed=args.seed)
    personas = pg.generate(args.n_personas)
    console.print(f"Generated {len(personas)} personas (seed={args.seed})")

    # Run experiment
    exp_cls = EXPERIMENTS[args.experiment]
    exp = exp_cls(
        n_trials_per_cell=args.n_trials_per_cell,
        log_dir=args.log_dir,
        accountant=accountant,
    )
    console.print(
        f"Running {len(personas)} personas × {len(exp.conditions())} conditions × "
        f"{args.n_trials_per_cell} trials = "
        f"{len(personas) * len(exp.conditions()) * args.n_trials_per_cell} trials"
    )

    results = exp.run(personas)

    console.rule("[bold green]Done")
    console.print(accountant.report())
    console.print(f"Collected {len(results)} trial results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
