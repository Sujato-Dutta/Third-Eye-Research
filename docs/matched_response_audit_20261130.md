# Matched continuation response audit

Use the 20 fixed Qwen3-4B math seeds and the three existing draws per seed.
The direct and native continuations receive identical verified corrections
within each draw. All additional analyses are retrospective.

- Partition each shared evaluation set into four groups by correctness at
  the two starting checkpoints. Report the native-minus-direct increment
  contribution of each group. The four contributions add to the original
  response gap. Report fix rates on jointly wrong items, break rates on
  jointly correct items, and the fraction of first-step fixes undone.
- Compare the fraction of direct fixes already correct after the first
  update against the first update's recovery rate over all original
  errors. Shuffle first-update checkpoints across different seeds while
  preserving item identities. Treat this shuffle as a descriptive
  reference. Average the three draws within each seed before inference.
  Report ordinary 95% paired intervals resampling both seeds and shared
  items. Put the GSM8K target comparison first, with MATH-500 and MMLU
  alongside it.
- Score teacher-forced, token-weighted loss on each exact archived
  continuation batch at the two incoming and two outgoing adapters.
  Use the training label mask and the same uniquely hashed token sequence
  for both receivers. Pair loss reduction and benchmark gain within each
  seed and draw. This is a diagnostic of fit and held-out transfer.

A clear native deficit on shared GSM8K mistakes motivates the crossed
correction-source experiment. If the shared-mistake rates are similar
and already-fixed items account for most of the gap, prioritize the same
matched-batch test in a second backbone with a development-validated
first update. Wide or mixed estimates leave the choice open.

## Completed item audit

Lonestar6 CPU job **3625415** completed successfully on all 20 seeds and
60 draws. The four baseline-correctness groups sum to an overall
native-minus-direct increment of **−2.03 pp**. Items fixed by the first
update contribute **−4.79 pp** (ordinary joint 95% CI [−5.52, −4.14]).
Training from the updated checkpoint contributes **+0.46 pp** on items
both checkpoints had missed ([+0.24, +0.68]), **−0.30 pp** on items both
had solved ([−0.56, +0.01]), and **+2.61 pp** on items the first update
had broken ([+2.11, +3.15]).

| Evaluation suite | Native vs. direct fix rate on jointly wrong items | Paired difference and joint 95% CI | First-step fixes undone |
| --- | ---: | ---: | ---: |
| GSM8K | 22.78% vs. 19.25% | +3.54 pp [+0.99, +6.24] | 11.44% |
| MATH-500 | 7.90% vs. 5.85% | +2.05 pp [+0.83, +3.43] | 38.59% |
| MMLU | 1.89% vs. 1.38% | +0.51 pp [−0.11, +1.18] | 42.06% |

On GSM8K, the first update fixed 55.64% of all original errors. The observed
overlap among direct fixes was 85.25%, and the item-matched seed-shuffle
reference averaged 84.28%. Direct fixes concentrate on problems the first
update tends to repair across seeds. The jointly wrong comparison favors
the native update on GSM8K and MATH-500 under this recipe.

The next training test is the second-backbone replication. In the original
Llama-3.2-3B development screen, all four recipe means were below zero.
A fresh four-seed screen uses gentler recipes, fixing the eligible-recipe
criteria at +1 pp mean immediate utility and no more than 0.5 pp retention
loss. It scores development items only.
