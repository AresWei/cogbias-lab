# CogBias-Lab 🧠
### A Multi-Agent Framework for Studying *Interacting* Cognitive Biases in LLMs

> "Do LLMs replicate human cognitive biases? Most papers ask this one bias at a time.  
> But humans don't experience biases in isolation — they cascade, amplify, and cancel.  
> **CogBias-Lab is the first framework built specifically for studying bias *interactions*.**"

[![CI](https://github.com/AresWei/cogbias-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AresWei/cogbias-lab/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🎯 What problem does this solve?

Recent work (MindScope, CogMir, 2024-2025) has shown that LLMs replicate individual human cognitive biases — anchoring, framing, herd effect, etc. But three gaps remain:

1. **Isolation gap** — Existing studies test one bias at a time. Real cognition is messy and cross-contaminated.
2. **Persona shallowness** — Most use generic "you are a helpful assistant" prompts, missing the rich demographic variability that drives bias in humans.
3. **Reproducibility gap** — Many results don't replicate across model versions, with no systematic logging.

**CogBias-Lab** addresses all three with a rigorous, fully-instrumented experimental pipeline.

## 🔬 Core Research Contribution

We introduce **Cross-Bias Interaction Experiments (CBIE)** — a 2D experimental matrix where any two biases can be activated simultaneously to measure interaction effects. Example findings the framework can produce:

| Bias A × Bias B | Hypothesis | Why it matters |
|---|---|---|
| Anchoring × Conformity | Does peer pressure *amplify* or *override* numerical anchors? | Predicts behavior of LLM agents in pricing negotiations |
| Framing × Authority | Do agents defer to "experts" more under loss-framed prompts? | Critical for LLM-mediated medical decision support |
| Availability × Confirmation | Does recent retrieval bias what evidence agents accept? | Direct implication for RAG systems |
| Sunk-cost × Status quo | Compounding effect on agent task abandonment? | Affects long-running autonomous agents |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  Experiment Orchestrator                     │
│   (loads bias pair, persona set, scenario template)          │
└────────────┬────────────────────────────────────────────────┘
             │
   ┌─────────┴─────────┬──────────────┬──────────────┐
   ▼                   ▼              ▼              ▼
┌──────────┐    ┌──────────┐   ┌──────────┐   ┌──────────┐
│ Subject  │    │ Confeder-│   │ Confeder-│   │  Judge   │
│  Agent   │◄──►│ ate #1   │◄─►│ ate #2   │   │  Agent   │
│ (Persona │    │ (peer)   │   │ (peer)   │   │(scores   │
│  driven) │    │          │   │          │   │ outcome) │
└──────────┘    └──────────┘   └──────────┘   └──────────┘
       │              │              │              │
       └──────────────┴──────────────┴──────────────┘
                            │
                            ▼
              ┌──────────────────────────┐
              │   Trace Logger + Token   │
              │      Accountant          │
              └──────────────────────────┘
                            │
                            ▼
              ┌──────────────────────────┐
              │  Statistical Analysis    │
              │  (effect sizes, ANOVAs)  │
              └──────────────────────────┘
```

Every agent runs **chain-of-thought + self-reflection + memory consolidation**, generating ~3-8K tokens *per turn*. Each experimental condition runs 30+ trials for statistical power. A single 2-bias interaction study burns **~5-15M tokens**.

## 📂 Project Structure

```
cogbias-lab/
├── src/cogbias_lab/
│   ├── agents/              # Subject, Confederate, Judge agents
│   ├── personas/            # Demographically-rich persona generator
│   ├── experiments/         # Bias-specific experiment templates
│   │   ├── anchoring.py
│   │   ├── conformity_asch.py
│   │   ├── framing.py
│   │   ├── availability.py
│   │   └── cross_bias.py    # ⭐ Cross-bias interaction runner
│   ├── analysis/            # Statistical analysis & viz
│   └── utils/               # Token accounting, tracing
├── experiments/
│   ├── logs/                # Full conversation traces (JSONL)
│   └── results/             # Aggregated CSVs + plots
├── configs/                 # YAML experiment configs
├── tests/                   # pytest suite
├── docs/                    # Research design docs
└── .github/workflows/       # CI pipeline
```

## 🚀 Quickstart

```bash
git clone https://github.com/AresWei/cogbias-lab.git
cd cogbias-lab
pip install -e ".[dev]"

export ANTHROPIC_API_KEY=sk-ant-...

# Run a single classic-bias replication (Asch conformity)
python -m cogbias_lab.experiments.conformity_asch --n-trials 10

# Run a full cross-bias interaction study
python -m cogbias_lab.experiments.cross_bias \
    --bias-a anchoring \
    --bias-b conformity \
    --n-personas 20 \
    --n-trials-per-cell 30
```

## 📊 Why this needs serious token budget

A single Cross-Bias Interaction study (e.g. Anchoring × Conformity):

| Component | Tokens |
|---|---|
| Persona generation (20 distinct personas × 800 tok) | 16K |
| Each trial: 4 agents × ~6 turns × ~2.5K tok CoT | ~60K |
| Trials per condition cell: 30 | 1.8M |
| Conditions: 2 (bias A) × 2 (bias B) × 2 (control) = 8 | **~14.4M** |
| Judge re-evaluation pass | +1.5M |
| **Per study total** | **~16M tokens** |
| Studies in roadmap | 12 |
| **Project total** | **~190M tokens** |

This is *before* iteration, debugging, and the meta-analysis pass.

## 📈 Roadmap

- [x] Phase 0 — Framework skeleton + persona generator
- [x] Phase 1 — Replicate 4 classic biases (anchoring, conformity, framing, availability)
- [ ] Phase 2 — Run 6 priority cross-bias interactions
- [ ] Phase 3 — Cross-model comparison (Opus 4.7 vs Sonnet 4.6 vs Haiku 4.5)
- [ ] Phase 4 — Public dataset release on HuggingFace
- [ ] Phase 5 — Workshop paper submission (target: NeurIPS BeAgent Workshop)

## 📚 Related Work

- **MindScope** (2024) — single-bias detection, sets the methodological baseline we extend
- **CogMir** (2024) — replicates individual social-psych experiments; we generalize to interactions
- **Park et al. (2023)** *Generative Agents* — persona infrastructure inspiration
- **Aher et al. (2023)** *Using LLMs to simulate multiple humans* — psychometric replication

## 📄 License

MIT — see [LICENSE](./LICENSE).

## 🤝 Citation

If you use CogBias-Lab in research, please cite:

```bibtex
@software{cogbias_lab_2026,
  title  = {CogBias-Lab: A Framework for Studying Cognitive Bias Interactions in LLMs},
  author = {AresWei},
  year   = {2026},
  url    = {https://github.com/AresWei/cogbias-lab}
}
```
