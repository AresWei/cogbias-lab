# Research Design — CogBias-Lab

## Motivation

The literature on cognitive biases in LLMs (MindScope 2024, CogMir 2024,
Kim et al. 2025) has converged on a clear pattern: **LLMs replicate
many individual human cognitive biases when prompted appropriately**.
But the literature has a methodological gap: **virtually all studies
test biases in isolation.** Real human cognition does not work this
way. A juror facing a high-anchor prosecutor's sentencing recommendation
*and* peer pressure from co-jurors does not experience these biases
sequentially — they interact. Whether those interactions in LLM agents
are additive, multiplicative, or canceling is an open question that
matters for safety-critical multi-agent deployments.

## Hypotheses

**H1 (Replication)** Each of the four classical biases (anchoring,
conformity, framing, availability) replicates in our pipeline at
effect sizes consistent with the original literature, when run with
demographically diverse persona conditioning.

**H2 (Persona modulation)** Personas with **high need-for-cognition**
exhibit reduced anchoring effect compared to low-NFC personas. (This
is a well-documented human effect — does it carry over?)

**H3 (Cross-bias super-additivity)** When *both* an anchor and peer
pressure are present, the deviation from ground truth exceeds the
sum of either bias alone — a positive interaction effect. Hypothesized
because anchoring weakens the subject's prior, making them more
receptive to social information.

**H4 (Bias antagonism for framing × availability)** Loss-frame
priming + a vivid recent-cause prime should produce *less* extra
deviation than expected, because the loss frame triggers more
deliberative processing that partially counteracts availability.

## Experimental design

### Stage 1 — Classical replication
Each of {anchoring, conformity_asch, framing, availability} run as a
within-subject design across 30 personas × N=30 trials per cell.

| Experiment | Cells | Trials | Tokens (est.) |
|---|---|---|---|
| Anchoring | 3 | 90 × 30 = 2,700 | ~16M |
| Conformity (Asch) | 2 | 60 × 30 = 1,800 | ~22M (confederates burn extra) |
| Framing | 2 | 60 × 30 = 1,800 | ~11M |
| Availability | 2 | 60 × 30 = 1,800 | ~14M |

### Stage 2 — Cross-bias factorial
For each priority pair, run a 2×2 factorial:

1. Anchoring × Conformity (H3)
2. Framing × Availability (H4)
3. Authority × Conformity
4. Anchoring × Framing
5. Sunk-cost × Status-quo
6. Confirmation × Availability

Each pair: 4 cells × 30 trials × 30 personas = 3,600 trials × ~5K tokens
each = **~18M tokens per pair × 6 pairs = ~108M tokens**.

### Stage 3 — Cross-model comparison
Re-run the priority pair (anchoring × conformity) on Opus 4.7,
Sonnet 4.6, and Haiku 4.5 — does the interaction strengthen with
model scale, weaken, or invert?

## Why a Token Plan Bump Is Necessary

Three structural reasons this work cannot be done cheaply:

1. **Chain-of-thought is non-negotiable.** Without explicit reasoning
   traces we cannot diagnose *why* a bias appeared. CoT roughly
   triples the output token count.
2. **Multi-agent is non-negotiable.** Asch and cross-bias designs
   require confederates whose token cost scales linearly with N.
3. **Statistical power is non-negotiable.** Small interaction effects
   (which is what we expect — see Kim et al. 2025) require N≥30 per
   cell to detect with α=0.05 and power=0.80. Anything less is just
   anecdote.

The combined budget for Stages 1-3 is ~250M tokens before iteration.
With normal debugging overhead (~30%) the realistic ask is **~325M
tokens**.

## Outputs

- A reproducible benchmark suite (`cogbias-lab` Python package)
- A preregistered experiment log with token receipts
- A public dataset of trial transcripts (~5GB) on HuggingFace
- A workshop paper targeting NeurIPS BeAgent or ACL workshops

## References

1. Tversky, A., & Kahneman, D. (1974). Judgment under Uncertainty: Heuristics and Biases. *Science*, 185(4157), 1124-1131.
2. Asch, S. E. (1956). Studies of independence and conformity. *Psychological Monographs*.
3. Tversky, A., & Kahneman, D. (1981). The framing of decisions and the psychology of choice. *Science*.
4. Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *UIST '23*.
5. Aher, G., et al. (2023). Using Large Language Models to Simulate Multiple Humans. *ICML*.
6. Kim, et al. (2025). Cognitive Biases in LLMs: Anchoring, Status-Quo, Framing, Recency.
7. MindScope team (2024). Exploring cognitive biases in large language models through Multi-Agent Systems. arXiv:2410.04452
8. CogMir team (2024). Exploring Prosocial Irrationality for LLM Agents. arXiv:2405.14744
