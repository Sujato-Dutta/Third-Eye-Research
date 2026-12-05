# Llama math batch-size screen and trajectory audit

## Matched supervised-token exposure

Reuse the four frozen development seeds and verifier-passing training
corrections from the earlier Llama-3.2-3B math screen. Each seed yields
one randomly ordered pool of 32 unique verified corrections. Select
eight nested corrections, one from each group of four sorted by
supervised-token length. Minimize the difference in total token exposure
using only token lengths. Reject a pair if the difference exceeds 0.5%.

Both arms use rank 16, the same initial adapter and optimizer seed, a
learning rate of `1e-5`, and eight optimizer steps. With eight
example presentations per step, the 32-example arm sees two passes and
the eight-example arm sees eight passes. Exact supervised-token counts
are recorded per arm. This estimates the effect of exchanging repetition
for more unique examples at an approximately fixed solution-token
budget. Both arms use the frozen development items.

If the 32-example arm reaches mean development utility of at least +1 pp
with mean retention loss no greater than 0.5 pp, train the frozen recipe
on 12 fresh seeds and compare the response to two identical verified
continuation batches from each pair of starting checkpoints. The
qualification job prevents these GPU allocations if the screen falls
short. The rule is the same as in the earlier replication attempt.

| Work | Slurm job |
| --- | --- |
| Validate saved corrections and baseline scoring identities | `3642140` |
| Four-seed GPU screen | `3642141` |
| Development review and qualification | `3642142`, `3642143` |
| Development repairs and breaks by role | `3642751` |
| Conditional matched confirmation | `3642144`–`3642147` |
| Held-out confirmation review | `3642148` |

The development GPU request is capped at 7.5 A100 SUs. The conditional
confirmation reserves at most 168 additional A100 SUs.

## CPU trajectory transitions

Use the existing same-item differences at updates 1, 3, and 5. Report
repairs and breaks relative to the original checkpoint, and track which
first-update fixes were undone. Resample both seeds and shared items
within each role. For native trajectories this describes changes in
scored items as the training data evolves.

| Cohort | Slurm job |
| --- | --- |
| Original rank-16 Qwen3-8B math trajectories with verified archival contrasts | `3642160` |
| Original rank-16 math on the remaining three backbones | `3642757` |
| Rank-32 math, four backbones | `3642161` |
| Rank-16 and rank-32 code, four backbones | `3642162` |

Job `3642757` uses 12 sealed rank-16 trajectories from Qwen3-4B,
Llama-3.2-3B, and Llama-3.1-8B. It reports at updates 1, 3, and 5
and separates the half-rate policy difference into repairs and breaks.
The later policies harvest their own corrections, so this is a
decomposition of the measured policy contrast.

The rank-32 and code CPU audits depend on the corresponding completed
trajectory reviews.
