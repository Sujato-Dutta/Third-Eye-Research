# Third Eye experiment enhancements

This directory holds the archived-outcome audit and the LoRA continuation experiments. The manuscript is maintained separately.

## Archived-outcome audit

The audit verified the two archived prediction bundles against the completed review receipt. It covers 20 seeds, three continuation draws per seed and the original shared evaluation items. The resampling preserves the pairing across seeds, arms and items.

| Benchmark | Shared-error seed–item pairs | Sequential minus direct | Range across draws | Leave-one-seed-out range |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 1,801 | +3.54 pp | +2.94 to +4.33 pp | +3.27 to +3.81 pp |
| MATH-500 | 4,675 | +2.05 pp | +1.69 to +2.37 pp | +1.86 to +2.21 pp |
| MMLU retention | 6,574 | +0.51 pp | +0.46 to +0.56 pp | +0.43 to +0.56 pp |

The equal-role marginal response gap is −2.031 pp. Items whose correctness changed on the first update contribute −2.187 pp. The remaining items contribute +0.156 pp. Ordinary paired 95% intervals and the individual seed denominators are in `archive_audit.json`.

The archived sequential–direct variance gives a provisional 80%-power detectable effect of 3.83 pp on GSM8K and 1.81 pp on MATH-500 at 20 seeds. Recalculate precision from the actual transplant and fresh-adapter contrasts before committing to a confirmation sample.

## Lonestar6 pilots

| Stage | Slurm job | Scope |
| --- | --- | --- |
| Compute-node preflight | 3714608 | Passed for all four archived parents on `development`. Verified source, cache, ordered evaluation items and adapter checksums. |
| Frozen transplant, T | 3714614 | Four seeds, first continuation draw, evaluate T on shared GSM8K and MATH-500 errors. Four A100-hours maximum. |
| Fresh adapter, F | 3714615 | Same seeds, donor and optimizer seed. Train the fresh adapter while holding the first adapter fixed. Six A100-hours maximum. |
| T-only analysis | 3714603 | Check per-seed effects, composition share and the sampling rule. |
| Joint analysis | 3714604 | Check all four-arm contrasts on the same items. |

The original CPU preflight `3710147` passed all four tasks. The original transplant array `3710151` stopped before model loading because `gpu-a100-small` left `CUDA_VISIBLE_DEVICES` unset. The replacement `3712341` verified all three devices and loaded the model, then stopped at the exact-logit check before scoring. PEFT initialized the added adapter in BF16 while the original adapter used FP32. The December 26 release matches the original factor dtype before loading the saved weights and verifies that the restored tensors and starting logits match exactly. A local BF16 Qwen3 test passed the exact-logit check, transplant generation, fresh-adapter training and generation. On December 26 at 12:13 IST, Slurm reported all four updated CPU validations complete. The transplant was eligible on `gpu-a100-dev` and `gpu-a100` with no scheduled start. The fresh adapter and both analyses were pending on their dependencies.

The four retrospective pilot seeds are 2026110913–2026110916. They were selected by availability of complete archived endpoints on Lonestar6, with draw zero fixed. These are previously evaluated seeds. Any confirmatory claim requires independent seeds. The transplant pilot adds two effective LoRA updates through PEFT's additive adapter path. The parent adapter is verified to have zero effective update. Fixture checks verify that stacking this zero update preserves the original parent and direct logits, and that a fresh adapter preserves the first-update starting logits. The fresh arm checks that the first adapter stays frozen and the trainable capacity matches the direct arm.

The archive pilot is a screen. On GSM8K, the transplant screen requires an absolute mean S–T of at least 1.5 pp and matching direction in at least three of four seeds, or recovery of at least 75% of the observed S–D advantage with a positive composition effect in at least three seeds. Treat MATH-500 as a corroborating endpoint. S–F compares two continuation strategies and includes their difference in final effective capacity.

### December 26 pilot results

Both GPU jobs and both analyses completed. The transplant took 25m 32s of node time and the fresh-adapter job took 29m 25s. Each arm produced all four expected records. The table shows mean differences in shared-error repair rates across the four archived seeds.

| Contrast | GSM8K (pp) | MATH-500 (pp) |
| --- | ---: | ---: |
| Sequential − direct | +4.22 | +1.80 |
| Transplant − direct | +2.72 | +0.86 |
| Sequential − transplant | +1.51 | +0.94 |
| Sequential − fresh adapter | +5.04 | +0.83 |

The transplant recovered 64% of the GSM8K sequential advantage. Sequential beat the transplant on two of four seeds, so neither transplant criterion passed. Sequential beat the fresh adapter on three of four GSM8K seeds. Its leave-one-seed-out mean ranged from +3.79 to +7.09 pp. The MATH-500 estimate was smaller. These are retrospective pilot estimates from one continuation draw per seed. [Joint review](results/20261226/joint-review.json)

## Eight-seed inheritance screen

E1 adds seeds 2026110900 and 2026110917–2026110919 to the four completed archived pilots. Availability determined inclusion. Each new seed reuses donor draw zero, 25 optimizer steps, and the archived direct arm's optimizer seed. Both arms share a process and a model load. The CPU preflight checked all four archives, including the independently stored continuation endpoints for 2026110900.

Before scoring either arm, the GPU job checks fresh and direct initialization tensor by tensor. It replays the first original evaluation batch of each role for the parent, first update, native continuation, and direct update. The check requires exact agreement with all archived verifier verdicts in those batches. It also records exact decoded-text agreement where the archive retains the original text.

| Stage | Slurm job | Scope |
| --- | --- | --- |
| E1 archive validation | 3715240 | All four seed receipts passed. |
| E1 transplant and fresh adapter | 3715247 | Completed in 58m 56s on three A100s (2.95 allocated A100-hours). |
| E1 eight-seed review | 3715248 | Completed. All four criteria passed. |

The screen requires a mean GSM8K sequential-minus-fresh gain of at least 3 pp, a positive gain on at least six seeds, and a leave-one-seed-out mean above 1.5 pp for every omission. The MATH-500 mean must be at least −1.5 pp. The last bound operationalizes a substantial transfer reversal. The frozen criteria are in [e1_cohort.json](e1_cohort.json).

Sequential continuation improved shared-error repair by 3.79 pp over the fresh adapter on GSM8K, with positive effects on six of eight seeds and leave-one-out means from 2.86 to 4.83 pp. The MATH-500 mean was +0.97 pp. Both arms completed for each added seed and all four replay checks passed. [Eight-seed review](results/20261226/e1-review.json)

## Function-preserving preflight

`reparameterization.py` applies two deterministic orthogonal changes of basis and one signed permutation to each rank-16 inherited adapter. It verifies the effective weight update and both factor norms without materializing dense weight updates. It checks the trainable parameter count, starting logits, and exact greedy token IDs on four fixed training prompts. The preflight records the archived donor and optimizer settings for the subsequent matched comparison. It requires a passing E1 receipt before loading a model on a Slurm GPU. The CPU regression tests cover weight preservation, greedy token mismatch detection, and the signed-permutation control under fresh AdamW.

E2 reruns inherited continuation alongside the two rotations and signed permutation on seeds 2026110913–2026110916. All four arms use donor draw zero, fresh AdamW and the same learning rate, optimizer seed and step count. Each seed must pass the starting-function checks before training. The screen requires both GSM8K rotation means to exceed 1.5 pp in the same direction, both rotations to agree on the direction on at least three seeds, and the mean rotation effect to exceed both the mean absolute signed-control change and the mean absolute difference between rotation draws. MATH-500 is reported alongside GSM8K.

E2 GPU job `3716434` uses one three-A100 node for at most two hours, for a maximum of six allocated A100-hours within the eight-hour ceiling. CPU review `3716435` runs after GPU completion. Independent confirmation remains on hold. Use paired variance from the selected contrast to size any subsequent independent sample.

An informative width test pairs nested 8- and 32-example continuation batches within 0.5% supervised-token exposure using the same donor pool. Both width arms use 24 optimizer steps so the 192 example presentations are complete passes at either width. Record scarcity when a fixed matched batch is unavailable.

## Local audit

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = 'src;experiments'
$env:OPENBLAS_NUM_THREADS = '2'
.venv/Scripts/python.exe enhancements/audit.py --archives runs/deployment/revision_20261122/dgx_saved_outcomes.npz enhancements/lonestar_saved_outcomes.npz --receipt runs/deployment/revision_20261122/saved_audit_review.json --output enhancements/archive_audit.json
```

