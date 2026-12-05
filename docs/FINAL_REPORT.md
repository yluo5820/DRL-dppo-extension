# Does temporal correlation make diffusion-policy exploration more useful?

Final course-project report | December 5, 2026

## Research question and answer

**At a fixed environment-interaction budget, does correlating diffusion noise across the four executed actions improve DPPO learning beyond increasing independent noise, and does natural temporal ordering matter?**

We reproduced fine-tuning from released DPPO checkpoints and tested this question with a Can pilot, a three-seed Square comparison, frozen-policy continuations, and an optimizer ablation. Natural correlation did not show a consistent benefit over physically calibrated stronger iid noise. On Square, their mean final success was 75.73% versus 75.67%; learning-curve area and return favored stronger iid. Permuted correlation had a modest, uncertain average lead. Swapping samplers at fixed weights and shared states did not reveal a clear direct success advantage. An empirical KL cap lowered both correlated methods' performance and substantially reduced actor updates, leaving the precise optimization mechanism unresolved.

The result is a controlled negative finding in a specified setting, together with evidence that injected noise, physical exploration, and useful learning must be measured separately. It is not a general claim that correlated noise cannot help.

## Motivation and intervention

DPPO optimizes tractable denoising transitions inside a policy-gradient framework. We use the [official implementation](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648) of [Ren et al.](https://arxiv.org/abs/2409.00588v3). Our hypothesis was that temporally coherent action perturbations might produce useful movement rather than corrections that cancel each other. The same coherence could also interfere with precise control.

We replace independent reverse-step innovations with Gaussian noise whose temporal covariance is `C[i,j] = rho^abs(i-j)`, with `rho = 0.1`. Correlation spans four action positions, independently for each of seven action coordinates. Innovations are fresh at every reverse step and every environment decision; the initial latent remains iid. There is no correlation between separate action chunks. All 20 reverse steps use the chosen innovation covariance; only the final ten denoising stages are fine-tuned.

| Arm | What it tests |
| --- | --- |
| Original DPPO | Unchanged released-code reference |
| Controlled iid | Shared Gaussian sampling/scoring conventions |
| Natural correlation | Proposed temporal ordering |
| Permuted correlation | Same covariance spectrum and marginal variances, reordered by `[0,2,1,3]` |
| Stronger iid | Independent noise calibrated to similar frozen physical dispersion |

All controlled arms remove innovation and coordinate log-density clamps, use matching Gaussian sampling and scoring, and retain the released joint log-ratio division by 28. Thus the PPO surrogate remains tempered; it is not an ordinary unnormalized joint-likelihood ratio. Original DPPO stays separate. Every learned policy is evaluated with the same upstream low-noise sampler, so final-score comparisons primarily concern what training learned.

<!-- pagebreak -->

## Baseline reproduction: what matches the paper

The closest published reference is Figure 5's diffusion-RL comparison. Our saved configurations match its relevant Table A7 settings and the pinned released configurations. The alternative policy-parameterization comparison has different reported settings. The [baseline audit](BASELINE_COMPARISON.md) documents the distinction and the approximate curve extraction.

| Baseline | Completed training | Training seeds | Main outcome |
| --- | --- | --- | --- |
| Can | Full released 151-iteration run; 8.10M interactions | 1 | 197/200 success in separate final evaluation |
| Square | 31-iteration prefix; 2.16M interactions per run | 3 | 74.67% mean on paired 500-episode audits |

Both use state observations, MLP policies, four predicted/executed actions, 20 DDPM steps with ten fine-tuned stages, and 50 environments. We use released BC checkpoints rather than reproducing pretraining. Square retains the original 201-iteration learning-rate schedule while stopping early. The verified upstream source is commit `cc7234a`; this later public release is not asserted to be the exact revision behind every paper figure.

![Paper and local baseline curves at matched budgets](../checks/results/square-screen/baseline-comparison/baseline-comparison.png)

At 1.62M interactions, our Can training-stream success is **98%**, close to the approximate Figure 5 reading. At 2.16M, Square's three-seed training-stream mean is **72.83%**, versus an approximate paper reading of **73%**. Intermediate trajectories are also broadly similar. Paper values are rounded image readings, not original run arrays or statistical equivalence tests. [Figure 5, DPPO v3](https://arxiv.org/html/2409.00588v3#S5.F5)

Our evaluations differ from the paper's reported 50-episode protocol: the released loop produces 200 episodes, and later audits use 500 paired episodes. Square's **74.67% audit score** and **72.83% training-stream score** therefore belong to different cohorts. They must not be substituted for one another when comparing curves. The full Can endpoint also uses more interactions than its controlled pilots. Its matched-budget iteration-30 checkpoint was not saved, so that baseline prefix is supported by logs rather than a new checkpoint audit.

The supported reproduction claim is **released-code fine-tuning with close descriptive agreement over overlapping published learning-curve prefixes**. We did not reproduce BC training, full-budget multi-seed Square convergence, every paper baseline, or the paper's hardware and exact evaluation cohort.

<!-- pagebreak -->

## Learning results: the primary test

The Can pilot uses one training seed per arm and 1.62M interactions. Natural correlation and stronger iid both reach 197/200 successes in the separate final evaluation and have equal normalized learning-curve area, **89.67%**, over four logged evaluations. Their curves cross and their weights/actions differ. Equal counts are not evidence of an inactive modification. Can's high success leaves limited endpoint headroom; the later 500-episode audit gives 490 versus 491 successes, with different failure cases.

Square supplies the more informative comparison. Every arm runs three training seeds at the same 2.16M-interaction budget. Rho, permutation, and calibrated iid amplitude are fixed before the replication seeds. Seed 0 is the initial screen; seeds 1 and 2 are replications. [Protocol and verification](SQUARE_AND_AUDIT_PROTOCOL.md)

| Square method | Seed 0 | Seed 1 | Seed 2 | Mean success | Curve area | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original DPPO | 75.6% | 74.0% | 74.4% | 74.67% | 56.50% | 153.88 |
| Controlled iid | 74.0% | 70.8% | 72.2% | 72.33% | 54.42% | 151.81 |
| Natural correlation | 74.6% | 74.4% | 78.2% | 75.73% | 57.36% | 154.47 |
| Permuted correlation | 77.4% | 78.6% | 76.2% | 77.40% | 58.17% | 160.98 |
| Stronger iid | 73.2% | 79.6% | 74.2% | 75.67% | 58.33% | 159.12 |

Success and return use paired 500-episode final audits. Curve area is trapezoidal integration of four training-stream success evaluations, divided by the interaction budget; it is an approximate learning summary from a separate cohort.

![Square final success and learning-curve area](../checks/results/square-screen/baseline-comparison/square-final-results.png)

Natural correlation's success differences against stronger iid are **+1.4, -5.2, and +4.0 percentage points**, averaging **+0.07 points**. Its curve area and return are lower. Square retains substantial headroom, so saturation alone does not explain the absence of a consistent gain.

Permutation has the highest observed mean final success, but loses to natural ordering in one seed and has slightly lower mean curve area than stronger iid. Three seeds do not establish a reliable winner. All seeds and prespecified checkpoints are retained; technical quota failures were recovered with unchanged scientific settings and are recorded separately from learning outcomes.

<!-- pagebreak -->

## Mechanism: what noise changes, and what becomes useful

**Injected variance is not physical exploration strength.** With frozen weights, strong correlation increased end-effector dispersion and damaged success. We therefore calibrated the iid amplitude using 40-step end-effector spread, without using rewards for selection. The selected amplitudes were 1.075 for Can and 1.1 for Square. On fresh validation starts, stronger-iid/correlated dispersion ratios were approximately 1.032 and 1.035. This is a local match at the BC checkpoint, not equal exploration throughout training. [Calibration and scope](CONTROLLED_PILOT.md)

**More measured spread did not explain permutation's lead.** Its learned-policy endpoint variance was lower than natural correlation in eight of nine seed/checkpoint comparisons. The three-seed ratios were approximately 0.85, 0.80, and 0.88 at checkpoints 10, 20, and 30. All 7,200 short reset-state branches had zero reward. They measure early dispersion, not successful exploration near completion. Permuted innovations are also analytically rougher, despite usually smoother learned full trajectories; trajectory smoothness depends on the visited states. [Mechanism analysis](SQUARE_MECHANISM_ANALYSIS.md)

**Frozen crossover tests direct sampler utility.** We held learned weights and starting simulator states fixed, then swapped natural, permuted, and stronger-iid samplers. Full continuations began at physical steps 80 and 200 of 20 reference trajectories. Eight paired noise draws were used per state. The original crossover completed 12,480 continuations; the KL-budget follow-up added 11,520 on the same bank.

| Frozen learned-policy comparison | Step 80: permuted minus natural | Step 200: permuted minus natural |
| --- | ---: | ---: |
| Original trained policies | +0.78 pp | +0.07 pp |
| KL-capped trained policies | -0.26 pp | +0.28 pp |

These are acquisition-success differences among states not yet successful at branching, averaged across the specified learned checkpoints. Paired reference-reset intervals include zero in all four cases; no clear direct benefit over stronger iid appears either. The eligible state counts are 20 at step 80 and 15 at step 200. Thousands of continuations do not constitute thousands of independent starting states. [Crossover results](SQUARE_CROSSOVER_PROTOCOL.md) and [KL follow-up](KL_BUDGET_PROTOCOL.md)

This weakens a simple explanation that permutation is inherently a better sampler at fixed weights on these states. It does not rule out different training-time state visitation or useful effects elsewhere. A reference-controller state bank is not representative of every learned policy's state distribution.

**Covariance also changes PPO.** For a Gaussian transition with covariance proportional to C, the mean score weights residuals by `inverse(C)`. Changing temporal covariance therefore changes both sampled behavior and gradient weighting. Equal covariance eigenvalues do not isolate exploration from optimization. Common-input measurements show permuted-trained final policies moved 15.6% farther from BC on average before the KL ablation, but a scalar distance does not say whether those changes were useful.

<!-- pagebreak -->

## KL-budget ablation: a useful negative result

To test whether the small permutation lead survived a common update constraint, we trained natural and permuted correlation for three seeds each with a **0.05-nat conditional-KL cap**. The threshold came from the median of 156 earlier update measurements, without reward-based selection. It constrains mean exact Gaussian transition KL on a 256-transition rollout bank, not marginal action KL or global policy change.

The guard checks each Adam proposal, backtracks the first violation, and stops actor updates for the remaining minibatches of that rollout. All critic minibatches and environment interactions are preserved. Every enforcement check passed. [Fixed protocol and complete results](KL_BUDGET_PROTOCOL.md)

| Method | Uncapped success | Capped success | Change | Actor proposals retained |
| --- | ---: | ---: | ---: | ---: |
| Natural correlation | 75.73% | 66.20% | -9.53 pp | 38.4% |
| Permuted correlation | 77.40% | 68.20% | -9.20 pp | 46.5% |

All six capped runs score below their corresponding uncapped controls. Return and curve area decline too. Permutation's capped seed differences are 0, +7.2, and -1.2 points. Its +2.00-point mean lead has a fixed-policy paired-reset interval of -0.93 to +4.87; this is not an interval over new training seeds. The cap did not clearly change the relative advantage.

![Retained actor work and the timing of its restriction](../checks/results/square-screen/kl-budget/update-count.png)

Fewer updates plausibly contribute to the loss. Five of six runs stop on the first proposal of their first actor-learning round. Before checkpoint 10, only 32.9% of actor proposals are retained and mean success is already 8.17 points lower. Across six arm/seed observations, retained count correlates with final success at 0.86, but with change from each uncapped control at only 0.59; omitting the worst natural run reduces the latter to 0.13.

The guard chooses counts in response to policy changes and visited states, so this association does not identify a causal share of the loss. It also changes update timing and directions. Mean enforcement-bank KL is about 0.045 for both arms, while guard-holdout KL differs and is above 0.05 for permutation on average. The finite-bank constraint did not equalize optimization everywhere. Choosing a threshold from update endpoints also does not make stopping at the first intermediate crossing a mild intervention.

<!-- pagebreak -->

## Conclusions and limits

The tested hypothesis was reasonable: sustained perturbations could make exploration more useful. The completed evidence does not support a consistent performance benefit from natural within-chunk correlation beyond the physical-strength control. That conclusion rests on learning results, individual seeds, and behavioral controls rather than a single equal success count.

| Supported statement | Statement the evidence does not support |
| --- | --- |
| The released DPPO fine-tuning implementation learns successfully; overlapping baseline curves resemble the relevant paper curves. | Exact reproduction of all paper settings, seeds, curves, or benchmarks. |
| Correlation changes actions, physical dispersion, and learned weights. | Similar final success means the modification did nothing. |
| Natural correlation shows no consistent gain beyond stronger iid in this tested regime. | Correlated noise is universally ineffective, or the methods are statistically equivalent. |
| Permutation has a modest, seed-dependent average lead. | Permutation is reliably superior or its causal mechanism is established. |
| Frozen sampler swaps show no clear acquisition-success benefit on the shared bank. | Exploration history has no role, or effects cannot occur on other states. |
| The tested KL cap lowers performance and actor work. | Fewer updates alone explain the loss, or equal local KL makes optimizer effects equal. |

Four limits define the scope. First, Can has one training seed and Square three, with seed 0 used for screening. Paired episodes improve comparisons of fixed policies but do not create independent training replications. Second, learning curves contain only four evaluations in the controlled budget. Third, physical calibration is local to a frozen policy and the continuation bank contains only 20 reference trajectories. Fourth, the intervention uses weak correlation inside four-action chunks, state-observation MLP policies, released BC weights, and the retained tempered PPO surrogate. Other horizons, strengths, tasks, architectures, or cross-decision correlation remain untested.

This project is a mechanism study rather than a claim of a new best-performing algorithm. Its contribution is separating noise strength from temporal ordering, showing why physical spread alone is insufficient, and exposing the limits of a scalar KL constraint as an optimization control. The findings are exploratory; multiple checkpoints, samplers, and diagnostics are not independent confirmatory tests.

## Completion and future work

**The current investigation is complete at the stated scope.** We have a working baseline, a motivated modification, controls, training replications, mechanism tests, and an explanation of which conclusions remain unresolved. A positive result or a fully causal account of the small permutation gap is not a completion requirement.

An optional final control would fix 85 full actor steps per learning round without a KL guard, for both orderings and three seeds. It would test whether reduced actor work can reproduce the degradation, without claiming to match adaptive timing or achieved KL. It is not implemented or submitted, and it is not required for this report. If pursued, it should end after that comparison regardless of outcome.

PPO ratio normalization, execution-aware noise when prediction exceeds execution horizon, cross-chunk coherence, and denoising credit assignment remain separate future directions. They do not automatically extend this project. The [research plan](RESEARCH_PLAN.md#examples-of-potential-future-directions) preserves the broader alternatives and prior-work cautions for teammates.

<!-- pagebreak -->

## Evidence and reproducibility

All reported experiments are complete. Campaign receipts check source/input hashes, finite weights, frozen-base preservation, changed trainable tensors, checkpoint reload, evaluation completion, and diagnostic consistency. The crossover verifies prefix replay and unchanged actor weights. KL diagnostics were independently recomputed from saved Gaussian parameters. Infrastructure failures were preserved and recovered with unchanged scientific settings; they were not counted as unfavorable completed runs or silently discarded.

The source repository is [yluo5820/DRL-dppo-extension](https://github.com/yluo5820/DRL-dppo-extension). The upstream pin and license are in [UPSTREAM.json](../UPSTREAM.json) and [third-party notices](../THIRD_PARTY_NOTICES.md). Raw trajectories, downloaded checkpoints, and cluster access details remain outside Git. Public summaries include numerical results, provenance hashes, scripts, and figures. Recomputing analyses that use raw runs requires the corresponding retained inputs.

| Evidence | Artifact |
| --- | --- |
| Baseline settings, curve readings, and differences | [Baseline comparison](BASELINE_COMPARISON.md), [comparison.json](../checks/results/square-screen/baseline-comparison/comparison.json) |
| Can learning curves and calibrated controls | [Can analysis](CAN_PILOT_ANALYSIS.md), [controlled summary](../checks/results/controlled-analysis/analysis.json) |
| All three Square seeds | [Replication summary](../checks/results/square-screen/replication-progress.json) |
| Physical exploration, smoothness, and PPO diagnostics | [Mechanism analysis](SQUARE_MECHANISM_ANALYSIS.md) |
| Frozen-policy sampler crossover | [Protocol/results](SQUARE_CROSSOVER_PROTOCOL.md), [numerical analysis](../checks/results/square-screen/crossover/analysis.json) |
| KL cap and actor-count follow-up | [Protocol/results](KL_BUDGET_PROTOCOL.md), [count analysis](../checks/results/square-screen/kl-budget/update-count-analysis.json) |
| Complete artifact inventory | [Results README](../checks/results/README.md) |

The baseline comparison is generated by `scripts/compare_paper_baselines.py`; the Square summary figure by `scripts/plot_final_results.py`. The existing analysis scripts generate the Can, mechanism, crossover, and KL artifacts listed above. The final PDF is rendered from this Markdown by `scripts/render_final_report.py`; the Markdown remains the editable report.

## References

1. Allen Z. Ren et al. **Diffusion Policy Policy Optimization.** arXiv:2409.00588v3, 2024. [Paper](https://arxiv.org/abs/2409.00588v3). Figure 5 is the baseline curve reference; Tables A7/A9 distinguish experiment settings.

2. **Official DPPO implementation**, pinned at `cc7234ad7ff39a8f32de3af903606723a16f0648`. [Source](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648). Reused under its MIT license.

3. **This project's fixed protocols and numerical records**, linked above. These support the modification, control, and mechanism results; they are distinct from claims reported by the DPPO authors.

Approximate paper-curve points derive from a crop of Ren et al.'s Figure 5, licensed CC BY 4.0; source attribution, crop coordinates, extraction method, and hashes are recorded in the baseline comparison. No original paper uncertainty bands or per-seed arrays were reconstructed.
