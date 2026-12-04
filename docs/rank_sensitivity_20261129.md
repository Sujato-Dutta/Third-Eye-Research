# LoRA rank and horizon sensitivity

The active study compares LoRA ranks 16 and 32 with alpha 32 and 64.
Every repeat uses the corresponding rank-16 seed values and the same
task-specific splits. The short study uses three two-example candidates,
50 optimizer steps per update, and three continuation draws per candidate.
The longer study uses eight-example batches and 25 steps per update, with
native and half-learning-rate branches after a shared first update. Each
longer trajectory supplies both the update-three and update-five scores.

| Rank | Two-update runs | Five-update math trajectories | Five-update code trajectories |
| --- | ---: | ---: | ---: |
| 16 | 64 complete | 16 complete | 16 queued |
| 32 | 64 queued | 16 queued | 16 queued |

The short study has eight seeds per task on Qwen3-4B, Llama-3.2-3B, and
SmolLM3-3B, and four per task on Qwen3-8B and Llama-3.1-8B. The longer
study has four seeds per backbone per task on the two Qwen and two Llama
backbones. Work remaining is 64 short runs and 48 paired trajectories.
The separate 20-seed matched-batch comparison remains the primary test of
diminishing returns after a beneficial update.

## Active Lonestar6 submissions

The December 2 replacement queue preserves the planned seed grids.
Three saved rank-32 math parents and the first rank-16 code trajectory
passed CPU recovery. The table lists outstanding production and reviews.

| Work | Slurm jobs |
| --- | --- |
| Two-node launcher validation | `3632010` |
| Rank-32 short runs, math | `3632013`, `3632014` with review `3632015` |
| Rank-32 short runs, code | `3632016`, `3632017` with review `3632018` |
| Llama-3.2-3B trajectories | Math `3632019` and review `3632020`. Code `3632021` and review `3632022` |
| Other backbones, longer math, rank 32 | `3632023`, `3632024` with review `3632025` |
| Other backbones, longer code | Compatibility `3632029`. Rank 16 `3632030` and review `3632031`. Rank 32 `3632032` and review `3632033` |

On November 30, all pending rank-8 production jobs were removed. Mixed
jobs were replaced with their rank-16 or rank-32 work. The two existing
rank-32-only short jobs retained their priority. The longer comparisons
at ranks 16 and 32 retain their task and seed pairing. This reduces the
GPU wall-time reservation by
about 2,070 SUs. Actual billing depends on allocated runtime.

The output tree is on scratch. All replacement runs depend on the
two-node shared-path check. The remaining code trajectories for
Qwen3-4B, Qwen3-8B, and Llama-3.1-8B also depend on code compatibility.

## Paper comparison

Use paired seed and item comparisons between ranks and report short and
long results by task. Some historical rank-16 short runs used GH200s.
All new runs use A100s. Treat differences across hardware as cross-cohort
sensitivity comparisons. Four seeds per longer cell support
exploratory estimates with uncertainty. Report the correction-starved
trajectory counts and preserve those trajectories in the analysis.

The central empirical result is the change in response to the same next
batch after a beneficial first update. Rank and horizon sensitivity test
its surrounding generality. A rank or task interaction can narrow the
scope of the paper's conclusions and should remain visible in the results.
