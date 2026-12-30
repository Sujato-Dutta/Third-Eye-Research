# E1 confirmation design

The four-seed BF16 reproducibility check uses the cutoffs in `e1_match.py`. Confirmation requires that check to pass. A matched GSM8K mean of at least 4 pp supports proceeding with the most cost-effective adequately powered design. A passing mean from 3 to 4 pp gives priority to a larger independent item panel. A positive mean with a failed gate calls for an audit of the paired rerun and archive. A nonpositive mean ends inheritance as the primary claim.

## Precision

The CPU simulation draws paired seed rows and whole item columns from E1. Each item column retains eligibility and both arm outcomes jointly across seeds. For larger pools, the simulation scales the number of draws from the 139 distinct eligible item profiles by the proposed evaluation pool size. All expanded sizes in the table include the 1,319 official test items. This projection assumes unused GSM8K training items yield shared errors at the official test rate and have similar paired outcome variability.

| Seeds | Total items | 95% half-width (pp) | Power at +2.5 pp | Power at +3.0 pp | Power at +3.79 pp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1,319 | 3.64 | 27% | 37% | 53% |
| 32 | 1,319 | 3.39 | 30% | 40% | 59% |
| 16 | 2,500 | 3.28 | 32% | 44% | 62% |
| 20 | 3,500 | 2.80 | 40% | 54% | 74% |
| 24 | 4,500 | 2.51 | 50% | 65% | 85% |

Power here is the probability of a positive lower 95% confidence bound. Including the requirement that the estimate reach +2.5 pp gives approximately 65% power at +3 pp for the 24-seed, 4,500-item design. With half the projected rate of eligible items in the supplement, power against zero drops to 56%. The 32-seed, 7,500-item sensitivity projects 84% power against zero at +3 pp, falling to 74% at half yield and 69% with the +2.5 pp point-estimate requirement at full yield. The 16-seed, 7,500-item sensitivity is the leaner option if the matched effect remains near +3.79 pp. It projects 81% power against zero at +3.79 pp and 61% at +3 pp. At half yield, these drop to 75% and 55%. [Simulation output](results/20261227-e1-match/precision_expanded.json)

Under a normal approximation, 80% power against zero at +3 pp requires a 95% half-width of about 2.10 pp. Requiring the point estimate to reach +2.5 pp as well tightens that planning target to about 1.16 pp.

## Candidate items

The source is the project’s pinned GSM8K train revision. The audit checked archived source IDs and canonical prompts, the official test prompts, the seed-42 reservation used for early development and harvesting, and the bound positive-regime and short-horizon split manifests. It excluded 1,280 exact matches among training rows and one near-duplicate. This left 6,192 candidates in fixed hash order. The 2,500-, 3,500-, and 4,500-item designs use nested supplements of 1,181, 2,181, and 3,181 items. Confirm historical coverage before sealing the evaluation manifest. The projection also needs an outcome-blind check of eligibility yield and scoring throughput before freezing a confirmation sample. [Pool audit](results/e1-pool-audit/screened/pool_audit.json)

## Evaluation and compute

- Cache greedy parent outputs under the pinned model, prompt rendering, evaluation precision, software versions and item-order hash. For cross-seed reuse, verify that the parent adapters have zero effective updates and check a deterministic replay. Initial sampled corrections remain seed-specific.
- On the supplementary pool, evaluate the first adapted checkpoint on parent errors. Score inherited and fresh continuation on the identical ordered intersection of errors. Score the official GSM8K test, MATH-500 and MMLU in full for parent, first update and both primary arms, retaining item-level outputs. Report the official GSM8K result alongside the primary paired estimate and both panel-specific denominators.
- For each benchmark report shared-error repairs, breaks among first-update-correct items, and accuracy. Report the protocol-weighted official utility contrast. The confirmation criteria require a positive lower 95% bound and a mean of at least +2.5 pp on GSM8K, positive MATH-500 and leave-one-seed-out estimates, and utility noninferiority within 1 pp.
- Prioritize S and F. Use archived timings to allocate D and T only if the primary arms, official scoring, and the conditional width experiment fit. Four archived seeds took 2.04–2.93 A100-hours for the initial and first continuation harvests combined. Caching parent greedy harvesting removes about 0.36–0.47 hours per new seed, while sampled revisions still run independently. A full official scoring pass took about 41–43 minutes per checkpoint. With cached parent scoring, the three remaining full official passes plus harvesting alone imply roughly 3.7–4.6 hours per seed before training or supplementary evaluation. At 24 seeds that is about 89–110 hours for those stages alone. Prior experiment costs and the conditional width study must also fit the 100 A100-hour campaign limit.

The expanded-item design improves precision. The current projections and timings provide no design that reaches 80% power at +3 pp within the campaign cap. Final seed count, item manifest, and budget reservation require the matched rerun decision and measured scoring cost. The remaining experiments are independent confirmation and the conditional matched-token width study.
