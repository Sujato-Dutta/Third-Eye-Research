# Matched continuation replication

## Experiments

1. Reanalyze all 20 sealed Qwen3-4B math parents. The item-level gap between
   the native and direct increments decomposes exactly into overlapping
   repairs, first-step fixes undone, native recovery of first-step regressions,
   breaks under the direct update on those regressions, and differences on
   items the two starting states agree on. Report each component and the
   absolute starting accuracies for target, OOD, and retention. Export the
   existing numeric-extraction, Python-syntax, and word-length audit for the
   five-backbone study with its original coverage and definitions.
2. Measure teacher-forced loss on the exact correction tokens and compute
   effective LoRA weight distances and successive-update alignment on the
   same sealed endpoints. Treat associations with the response gap as
   exploratory. The 13 archived parent endpoint sets are transferred to
   scratch. Seven are already available there.
3. Screen four development seeds for Llama-3.2-3B math and four distinct
   development seeds for Qwen3-4B code. The largest eligible mean immediate
   gain determines each stream's recipe. Eligibility requires four usable
   seeds, at least +1 pp mean utility, and at most 0.5 pp mean retention loss,
   all on the development splits. Llama math takes priority if both streams
   qualify. No confirmation starts if neither qualifies.
4. Confirm in the selected stream on 12 fresh seeds and two continuation
   draws per seed. Each draw uses an identical verified donor batch, order,
   optimizer seed, and training budget from the parent and first-update
   checkpoints. Commit the model states and donor batches before final
   scoring. Archived scarcity is retained in the full cohort. Report the
   first-step gain, matched increment gap, final native change, and per-role
   components with paired seed-and-item intervals. Use the same independently
   frozen scoring items for both starting states in each pair.

## Lonestar6 submissions

| Work | Slurm jobs |
| --- | --- |
| Saved item components and formatting export | `3625732` |
| Existing Llama math development screen and review | `3625438`, `3625439`, `3625440` |
| Input and runtime path validation | `3625733` |
| Qwen code development screen and review | `3625734`, `3625735` |
| Recipe qualification | `3625736` |
| Matched confirmation, four groups of three seeds | `3625737`–`3625740` |
| Sealed confirmation review | `3625741` |
| Token-loss measurement, seven local seeds | `3625432` |
| Further token-loss and LoRA geometry | Submission waits for checked transfers |

The new matched program requests at most 180 GPU SUs, including 12 for
the code screen and 168 for four 14-hour, three-GPU confirmation nodes.
This is the reservation ceiling. It excludes earlier queued work and the
additional token-loss job, which requests 3.5 GPU SUs. The scheduler has no
confirmed start time. All evaluation and training use Slurm compute nodes
and write to scratch. The existing rank-16 and rank-32 runs are separate.

The selected recipe is a verification-limited small-batch update. The panel
can establish replication at the measured recipe and task. A reset or
regularization intervention would require an empirical target from this
panel. No mitigation job is part of this submission.
