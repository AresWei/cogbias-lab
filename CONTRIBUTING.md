# Contributing to CogBias-Lab

Thanks for your interest! This project welcomes contributions in
several directions:

## Where to contribute

1. **New bias experiments.** Add a new file under
   `src/cogbias_lab/experiments/` following the pattern of
   `anchoring.py` or `conformity_asch.py`. Subclass `BaseExperiment`
   and implement `conditions()` and `run_trial()`.

2. **New cross-bias pairs.** Edit `cross_bias.py` to add a new
   factorial design. The framework is generic — you mostly need
   to provide the prompt template and confederate scripts.

3. **Persona enrichment.** The current `PersonaGenerator` produces
   templated backstories. Contributions that improve persona
   richness (e.g. integrating the GPT-personas dataset) are welcome.

4. **Analysis tooling.** Better statistical tests, visualizations,
   meta-analysis across runs.

## Development workflow

```bash
git clone https://github.com/YOUR_USERNAME/cogbias-lab
cd cogbias-lab
pip install -e ".[dev]"
pre-commit install   # optional but recommended

# make your changes
black src tests
ruff check src tests
pytest

# submit a PR
```

## Code style

- Black, line length 100
- Ruff for linting (E, F, I, N, W, UP)
- Type hints encouraged but not strictly enforced
- All new functionality requires tests
- All experiment code must use `TokenAccountant` so the ledger
  stays complete

## Reporting issues

Please include:
- Python version
- The exact command you ran
- The full stack trace
- For reproducibility, the random seed you used
