# Square natural/permuted correlation with a KL budget

Specified December 4, 2026, following the [completed frozen crossover](SQUARE_CROSSOVER_PROTOCOL.md). The user authorized implementation, documentation, a repository push, and submission of **six training runs: natural and permuted correlation for seeds 0, 1, and 2**. The design is retained below, followed by submission, interim progress, and completed results.

**Completed December 5 at 08:11:01 EST.** Preparation and all six scientific runs passed. The tested cap reduced final success and learning-curve area for both methods; the small average permutation advantage remains uncertain. Complete results follow the historical submission/progress records below.

## Question

Does permutation's modest average performance advantage persist when both methods obey the same empirical conditional-KL cap during PPO updates? The frozen crossover found little direct sampler benefit and greater mean cumulative departure from BC under permutation on common inputs. An update constraint tests the role of update magnitude; it does not hold gradient direction or exploration history fixed.

The primary comparison is permuted minus natural success at checkpoint 30, reported per training seed and as an equal-weight three-seed mean. Compare this difference with the corresponding unconstrained v11 difference (+1.67 percentage points on average). Also report each method's absolute change from v11, learning-curve area, return, capped completion time, and the unchanged common-state continuation task. The existing v11 runs are historical controls, not newly randomized simultaneous control runs.

## Budget chosen before new outcomes

**The cap is 0.05 nats.** Pool all 156 actor-update endpoint mean exact conditional-KL measurements from the six completed v11 natural/permuted runs: 26 updates per run, seeds 0/1/2, both arms. Their median is **0.04995223507285118**; round to two decimal places. The calculation uses no rewards, success scores, best-checkpoint selection, or v13 outcomes.

`scripts/select_kl_budget.py` verifies the six original diagnostic-file hashes, checks their values against the completed mechanism analysis, and produces [the frozen selection artifact](../checks/results/square-screen/kl-budget-setup/budget-selection.json). This is an informed follow-up chosen after v11, not a claim that the threshold was specified before that earlier experiment.

For fixed transition covariance `sigma² C`, measure

`KL(old || new) = 0.5 * ||L_C⁻¹ (mu_new - mu_old) / sigma||²`.

Sum over all 4×7 action coordinates, then average over sampled denoising transitions. **Do not divide by 28 or sum over the ten denoising stages.** The reference is the policy that generated the current rollout, not the immediately preceding minibatch. Both arms use the same numerical cap in their own covariance metric; that does not make their covariance geometry identical.

## Enforcement

Reuse the v11 deterministic control-bank selection: 128 evenly spaced flattened denoising transitions from each of two rollout splits, giving **256 transitions per full training iteration**. Hold the bank fixed throughout that PPO update. Cache the old transition means and fixed standard deviations.

1. Compute the ordinary Adam actor proposal using the unchanged PPO loss.
2. Evaluate the exact conditional KL on the control bank after the proposal. If its mean is at most 0.05, accept the full step.
3. On the first over-budget proposal, search the line from the previous accepted parameters to the proposed parameters with **12 bisection refinements**. Retain only explicitly measured feasible candidates. Accept the largest feasible fraction found by this search and stop actor steps for the rest of that rollout's PPO passes.
4. A fractional step keeps Adam's newly computed moments, as a smaller learning-rate step would. If no positive tested fraction fits, restore both the parameters and the previous Adam state. Subsequent skipped steps do not advance Adam. Reset the guard for the next rollout.

The previous accepted point remains feasible; the search does not assert global monotonicity of KL along a neural-network parameter segment. The cap is enforced on the finite control bank, not globally over all possible states. It constrains update magnitude rather than guaranteeing identical achieved KL or identical numbers of actor steps across arms. Report budget utilization and actual step counts.

Keep **all critic minibatches**, rollout interactions, and scheduled minibatch permutations. The original PPO loop remains unchanged; a separate agent attaches a guard to its actor optimizer. Disable the upstream `target_kl=1` stop based on the tempered likelihood ratio, replacing that stop with the explicit actor-only constraint. The PPO likelihood reduction itself remains the existing joint log-ratio divided by 28. No new random draws are consumed by enforcement or diagnostics.

All 156 original v11 actor-update rounds used the full 200 minibatches; the legacy early stop did not shorten those reference rounds. The local validation artifact records this check.

The retained loss, clipping, and last-minibatch gradient summaries include minibatches whose actor step was skipped. Use the guard's proposal/fraction/skip records to describe actual actor optimization; the loss-call count continues to describe critic work.

Nonfinite proposals/metrics, replay mismatches, input-integrity failures, or violations of the measured cap are technical failures. Low reward, no improvement, a nonbinding cap, or a monitor-bank KL above the control-bank cap are recorded outcomes and do not trigger tuning or removal of a run.

## Monitoring beyond the enforcement bank

Every training iteration saves old/new transition means, standard deviations, covariance factors, per-transition values, stage indices, and summary statistics for:

- **Control bank:** the 256 transitions used for enforcement.
- **Guard holdout:** deterministic shifted transitions from the same rollout, explicitly excluding control indices. These are withheld from enforcement, not from PPO training. Their KL is measured but not constrained.
- **Shared bank:** the unchanged v12 BC/iid noisy-input bank: 40 common observations, eight draws, ten trained stages, **3,200 transitions**. It is used only for diagnostics, never gradients, clipping, backtracking, or threshold selection.

Report own-covariance KL and a common iid reference metric on all three banks, including stage means and tails. The shared bank permits comparisons on identical inputs across arms; the other banks follow each arm's own visited states. `checks/verify_kl_budget.py` independently recomputes the saved values and checks accepted steps, endpoint bounds, the unchanged critic schedule, and consistency with the original diagnostics.

This distinguishes successful enforcement from generalization of the constraint. A lower training-bank value alone does not establish a smaller distributional change throughout the task.

## Training and evaluation held fixed

Start each run from the same released Square BC checkpoint used by v11. Retain the state-observation MLP, 20 DDPM stages, ten fine-tuned stages, four predicted/executed actions, iid initial latent, fixed innovation scale 1, and rho **0.1**. The two arms differ only in natural versus `[0,2,1,3]` covariance ordering. Gaussian sampling and scoring remain matched and unbounded.

Keep 50 environments, 400 rollout decisions, batch size 10,000, ten PPO epochs, the original optimizer settings, critic warmup, and **201-iteration learning-rate schedule**. Run iterations 0–30, including four evaluations and 27 rollout-training iterations: **2,160,000 primitive training interactions per run; 12,960,000 across six runs**. There are 26 actor-update rounds after critic warmup; the cap can reduce the number of accepted actor minibatches within them. Checkpoints remain 0/10/20/30.

Each run retains the 200-episode final evaluation and the existing 500-episode paired audits at checkpoints 10/20/30, using the unchanged low-noise evaluation sampler and reset/sample seeds. The short learned-policy exploration probes remain included.

Additionally, cross checkpoints **10 and 30** with all three v12 stochastic samplers on the unchanged reference bank, branch times **80/200**, and eight paired draws. This adds **1,920 frozen continuations per run**, 11,520 overall, and **4,608,000 interactions including prefix replay** across the six runs. These are diagnostic interactions, separate from training. Use the same acquisition/maintenance strata, full-horizon continuation, reward reconstruction, and exact prefix replay checks as v12. The bank is conditioned on a reference DPPO controller and is not an independent sample of every method's state visitation.

Analyze fixed-policy episode/reset uncertainty separately from variability over the three training seeds. Do not pool thousands of reused episodes as independent training replications. Keep checkpoints and all seeds, including unfavorable results.

## Implementation and validation

- Actor guard/model: `experiments/kl_budget.py`; agent attachment: `experiments/kl_budget_agent.py`.
- Launcher: optional `--kl-budget` and `--kl-reference-bank` in `scripts/experiment.py`; existing runs without these flags retain their original configuration.
- Campaign: `scripts/kl_budget_campaign.py`; six-task dispatch: `scripts/ice_kl_budget.sh`.
- Checks: `checks/kl_budget.py` and `checks/verify_kl_budget.py`.

Local checks cover feasible backtracking, full Adam-state rollback, stopping actor steps, bitwise inactive-cap parity, no added random draws, both real Square diffusion models, independent full-Gaussian KL agreement, shared-bank loading, logging, and iteration reset. Full-run configuration resolution checks the budget, agent, 50×400 rollout, ten PPO epochs, and original scheduler cycle. Array dispatch is checked for all six mappings and invalid-index rejection.

A new preparation job runs those model checks in the pinned Linux environment, performs **both-arm three-update simulator smokes**, verifies frozen/changed tensors and the saved budget diagnostics, and reloads each learned smoke checkpoint for a shared-state replay/continuation check. Scientific runs require both a successful Slurm dependency and a preparation receipt with matching manifest and source hashes. No favorable performance threshold is used.

## Cluster execution

Persistent root: `/storage/ice-shared/cs8803dml/yluo432-drl-dppo/square-kl-budget-v13`. Reuse existing released assets and the immutable v12 state/probe banks by reference. Preserve earlier outputs. Source, environments, and package caches are extracted/built node-locally; only results and provenance persist on the shared allocation.

Preparation requests one NVIDIA GPU, 16 CPUs, 64 GiB, and one hour. The dependent six-task array requests one NVIDIA GPU, 16 CPUs, 64 GiB, and **six hours per task**, with **at most two concurrent tasks**. Task mapping is 0/1 = seed 0 natural/permuted, 2/3 = seed 1, 4/5 = seed 2. Requests are allocation ceilings, not runtime estimates.

## Submission record — December 4, 2026, 23:09 EST

The implementation and setup were pushed before submission in commit **`6e0bc8ad91e1fe3ab7976704b098f669b261dd7f`**. Preparation job **7560735** and scientific array **7560736**, tasks **0–5**, were submitted from that immutable source. Slurm confirms `afterok:7560735`, cancellation if the dependency fails, and a two-task concurrency limit.

- Source archive SHA256: `6a858fdf511215171047fe1fd7b1b7ec7b63da466ccbc0ca1da7110539d300a4`.
- Input manifest SHA256: `28061064b560fcda877d612a8dddd18defaa7d4060a397b0b2962c85c0a186ba`.
- Array-wrapper SHA256: `22d672c1ac9067713ccdc503e2a25aa5793590b25ac3a3fb803aebcc2f74d7b6`.

Before submission, all eight referenced input files and the transferred archive, wrappers, embedded budget-selection artifact, and source commit were hash-verified on ICE. The underlying covariance policy, noise helper, episode metrics, checkpoint auditor, crossover implementation, and dependency constraints are byte-identical to v12. Shared storage passed a flushed-write check and reported about **206.6 GiB free** at submission; that space is shared with the class.

At the post-submission check, preparation was **pending `QOSGrpGRES`** and the six-run array was **pending `Dependency`**. Neither had a scheduler start estimate. Local model/configuration/dispatch checks have passed; Linux simulator smokes remain queued in preparation. A queued dependency does not mean those checks or the scientific runs have completed.

The [public submission summary](../checks/results/square-screen/kl-budget-setup/submission.json) records identifiers and provenance. Full commands, immutable archive, manifest, and receipts are kept locally in `checks/results/square-kl-budget-v13/`; the scheduler registry is `checks/results/cluster-jobs.json`. Remote outputs are `log/preparation` and `log/seed-{0,1,2}-{correlated,permuted}` under the campaign root above.

## Progress — December 5, 2026, 06:28 EST

Preparation **7560735** passed both simulator smokes, budget verification, checkpoint reload, and shared-state replay checks in 7m18s. Array tasks **0–3** completed successfully, covering seeds 0 and 1 for both arms. All four runs passed training verification, the 200-episode evaluation, 500-episode audits at checkpoints 10/20/30, and all 1,920 continuations per run. Both seed-2 tasks remain running, with last recorded training iterations 28 and 6 for natural/permuted, respectively.

| Training seed | Natural, KL cap | Permuted, KL cap | Natural, original v11 | Permuted, original v11 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 70.0% | 70.0% | 74.6% | 77.4% |
| 1 | 60.6% | 67.8% | 74.4% | 78.6% |

These are checkpoint-30 success rates on the same 500-episode audit cohort. Only two seeds are complete. The cap lowers performance relative to the corresponding v11 runs so far; permutation ties in seed 0 and leads in seed 1. No full three-seed conclusion is available.

Every completed control-bank update satisfies the 0.05 cap, and all critic minibatches were retained. Mean control KL is about 0.043–0.048 across these four runs. The guard permits 1,256–3,084 actor proposals per run out of the original 5,200 actor minibatches. Monitoring outside the enforcement bank remains important: permuted runs have mean guard-holdout KL around 0.059–0.062, above the numerical cap, which is explicitly an empirical control-bank constraint rather than a global guarantee.

Completed tasks took 2h02m49s–2h05m17s. Their median duration projects seed-2 completion around **07:23 EST for natural** and **08:11 EST for permuted**, including remaining audits and continuations. These are throughput estimates, not scheduler guarantees. The [partial numerical snapshot](../checks/results/square-screen/kl-budget-setup/progress.json) records all current stages, validation summaries, and the estimate basis.

## Completed results — December 5, 2026

All six tasks of array **7560736** completed with exit code 0; the last finished at **08:11:01 EST**. Every campaign passed checkpoint/frozen-base verification, independent KL recomputation, the standard evaluation, three 500-episode audits, and 1,920 frozen continuations. Across the study there are **12.96M training interactions and 11,520 continuations**. No jobs from this campaign remain pending or running.

The [complete numerical analysis](../checks/results/square-screen/kl-budget/analysis.json), generated by `scripts/analyze_kl_budget.py`, verifies all 606 compact input exports, source/manifest receipts, audit reset/sample pairing against v11, reward-derived outcomes, and continuation pairing/strata. Full per-update Gaussian recomputation passed on the cluster. Final shared-probe transition arrays were retrieved and checked against their diagnostic hashes. Raw inputs and receipts remain in the ignored local `checks/results/square-kl-budget-v13/` directory and on shared cluster storage.

| Seed | Natural, uncapped | Natural, KL cap | Permuted, uncapped | Permuted, KL cap |
| --- | ---: | ---: | ---: | ---: |
| 0 | 74.6% | 70.0% | 77.4% | 70.0% |
| 1 | 74.4% | 60.6% | 78.6% | 67.8% |
| 2 | 78.2% | 68.0% | 76.2% | 66.8% |
| Mean | **75.73%** | **66.20%** | **77.40%** | **68.20%** |

The cap lowers success in every arm/seed pair. Natural loses **9.53 percentage points** on average; permutation loses **9.20**. Mean learning-curve area falls from 57.36% to **52.19%** for natural and from 58.17% to **52.83%** for permutation. Mean return falls from 154.47 to **127.60**, and from 160.98 to **130.53**, respectively. This is a negative performance result for the tested 0.05-nat intervention at the fixed environment-interaction budget.

Permutation's capped success differences are **0, +7.2, and −1.2 points** across seeds. Its mean advantage is **+2.00 points**, versus +1.67 uncapped. A paired bootstrap over the shared 500 reset indices gives a fixed-policy interval of **−0.93 to +4.87** for the capped advantage and **−3.73 to +4.33** for the change in advantage (+0.33). These intervals condition on the saved policies; they do not estimate uncertainty over new training runs. There is no clear evidence that the cap changed the relative advantage.

## What the constraint actually controlled

| Measurement, mean over seeds and actor-update rounds | Natural | Permuted |
| --- | ---: | ---: |
| Exact KL on the enforcement bank | 0.04504 | 0.04477 |
| Exact KL on guard-holdout transitions | 0.04695 | 0.05802 |
| Update drift on shared inputs, common iid metric | 0.02304 | 0.02456 |
| Accepted actor proposals per run | 1,996.7 | 2,420.0 |
| Fraction of original 5,200 actor proposals retained | 38.4% | 46.5% |

Every measured enforcement-bank endpoint respects the cap. All 200 critic minibatches per update were retained. The cap removes many actor steps, and the amount differs between methods. Partial accepted steps count as proposals in the table; they are not claimed to equal full Adam steps.

On the identical v12 denoising probe, final departure from BC in the common iid metric falls from **0.8776 to 0.6329** for natural and from **1.0143 to 0.7208** for permutation: roughly 28–29% reductions. Permutation still has 13.9% larger mean cumulative departure. Thus the intervention changes learned policies and makes both closer to BC on that probe. It does **not** equalize update counts, drift outside the enforcement bank, or all aspects of optimization.

The lost performance is consistent with the constraint limiting useful adaptation, including its large reduction in actor steps. The experiment does not isolate that explanation from changed update directions and state visitation. A surviving numerical permutation advantage therefore cannot be used to rule out an optimization mechanism.

The new frozen continuations again show little direct sampler effect: permuted minus natural acquisition success is **−0.26 points at step 80** (paired reference-reset interval −1.93 to +1.51) and **+0.28 at step 200** (−0.33 to +1.12), averaged equally across the 12 learned weight settings. There is also no clear benefit over stronger iid. The 20 reference trajectories remain the sampling units, with 20/15 not-yet-successful states at the two branch times.

![Three-seed KL-budget outcome and actor update counts](../checks/results/square-screen/kl-budget/kl-budget.png)

## Implication for the research plan

Retain this negative ablation and its enforcement/generalization distinction in the report. The completed evidence supports a coupled exploration-and-optimization mechanism study; it does not establish a reliable temporal-correlation improvement or explain the small permutation lead causally. Further analysis should distinguish adaptation lost through fewer actor steps from differences in update geometry, using the saved diagnostics. Complete the paper-to-run baseline comparison and synthesis before expanding a threshold sweep. PPO ratio normalization remains a separate complementary direction. No additional training has been submitted.
