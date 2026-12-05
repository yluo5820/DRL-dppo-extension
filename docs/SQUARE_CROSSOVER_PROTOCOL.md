# Covariance crossover at fixed weights and states

Specified December 4, 2026, after the [three-seed mechanism analysis](SQUARE_MECHANISM_ANALYSIS.md). Submitted at **17:18 EST** and **completed at 21:04:38 EST** that day: preparation job **7553968** and all 13 tasks of array **7553969** exited successfully. All 39 scientific conditions and 12,480 continuations passed verification. The original design is preserved below, followed by the completed results.

## Question and interventions

Does permuting the denoising-noise covariance improve task completion when the policy weights and starting physical state are held fixed? Does the apparent PPO-drift difference remain when transition means are compared on a shared observation/denoising-state bank under a common metric?

Use the frozen natural-correlation and permuted-correlation checkpoints at iterations 10 and 30 for all three training seeds, plus the single released BC policy: **13 distinct weight settings**. Cross every weight setting with three stochastic samplers: natural correlation at rho 0.1, permutation [0,2,1,3] at rho 0.1, and iid amplitude 1.1. This gives **39 rollout conditions**. All samplers use the same 20 DDPM stages, ten fine-tuned stages where applicable, original iid initial latent, and unbounded Gaussian innovations. The iid amplitude is an existing control, not a claim of matched physical spread for every learned checkpoint.

This intervention changes the sampler while freezing weights. No PPO updates or critic guidance occur. Original final-score evaluations already used a common low-noise sampler, so the experiment tests a proposed exploration pathway, not an inference-time explanation for those original scores.

## Common state bank

Generate reference trajectories using the existing original-DPPO seed-0 checkpoint 20 and its common low-noise evaluator. Use 20 fresh reset seeds **900000–900019** and sample seed **920000** for the 20-environment reference batch. Save the executed action prefixes and observations at primitive steps **80 and 200**, giving 40 common branch points. The fixed times are intended to include later task behavior than the previous 40-step reset probes; record actual object/robot state and reward status rather than assuming they correspond to named manipulation phases.

Keep every reference episode and both times, including failures and already successful states. Record whether success occurred before the branch. Primary acquisition metrics use states not yet successful under the reference prefix; success maintenance is reported separately for states already successful. These strata are determined once by the reference policy and stay identical across conditions.

Reconstruct each starting state by resetting to its saved seed and replaying its identical action prefix. This preserves controller history without assuming that copying MuJoCo's physical state alone restores all wrapper/controller state. Before each continuation, verify the observation and prefix reward against the saved reference. A failed replay is an implementation error, not a reason to remove that state from the scientific cohort.

## Continuations and measurements

For each of the 39 conditions, run eight paired noise draws from every branch point, continuing to the original episode horizon of 400 primitive steps. Reset the sampling generator to **940000 + repeat** for each 20-state batch at each branch time and condition. Keep batching, state ordering, and numbers/order of Gaussian draws fixed so the underlying iid draws are paired across samplers. Save the draw identifiers.

Total: **12,480 continuations**, with **3,244,800 continuation interactions**. Replaying the prefixes costs an additional **1,747,200 interactions**, for **4,992,000** plus approximately 4,000 interactions to create the reference prefixes. Count all replay work in the compute report. This is a frozen diagnostic, not additional training or an RL sample-efficiency result.

Record task success, remaining episode return, capped time to first success after branching, success maintenance, EEF dispersion at fixed offsets, action roughness, and the fraction of normalized action coordinates outside [-1,1]. The last metric is an out-of-range proxy, not a measurement of every controller's internal clipping. Report task-quality changes alongside physical dispersion; do not equate lower or higher dispersion with useful exploration. Use within-checkpoint sampler contrasts as the primary comparison. Report checkpoint origin, training seed, checkpoint age, and branch time separately before any aggregate.

Bootstrap the 20 reference reset trajectories as clusters, retaining both branch times, all eight draws, and all paired conditions together. Keep training-seed results separate. A single BC policy is one reference weight setting, not three independent training replicas. If some prefix stratum is small, report its size and the resulting uncertainty; do not change branch times after seeing treatment outcomes.

## Common-state denoising probe

Use the bank observations and a fixed BC/iid denoising trajectory bank to provide identical noisy action inputs and denoising times to every saved actor. Evaluate checkpoint 0/10/20/30 transition means; checkpoint 20 adds only forward passes, not rollout conditions. Preserve the released fixed transition standard deviations, using the iid scale as a shared reference.

Measure BC-to-checkpoint and adjacent-checkpoint mean changes under a common iid covariance, then rescore those same displacements under natural and permuted covariance. Save mean and tail statistics by denoising stage and branch time. These are **checkpoint-to-checkpoint standardized mean changes**, not the original per-PPO-update KL, not the KL of final action distributions, and not proof of causal optimizer effects.

Load the fine-tuned actor for learned checkpoints. The existing `sample_frozen` helper uses `use_base_policy=True` and must not be reused unchanged, because it would bypass the learned actor. Prefer the validated controlled policy sampler with covariance configured explicitly; covariance buffers are nonpersistent and are determined by configuration. Verify that all sampled conditions load identical actor tensors for the same checkpoint.

## Decision after the experiment

1. **Consistent within-weight sampler benefit at task-relevant states:** supports a direct exploration/control effect. Check whether it persists across both weight origins and whether physical-strength differences explain it. A benefit only for each model's own training sampler suggests compatibility, not a universally better covariance.
2. **Little direct sampler benefit, but common-state drift differences remain:** prioritize a two-arm natural/permuted training ablation with an explicit exact conditional-KL budget, fixed rollout budget, and all three seeds. Select the budget from existing update statistics before new outcomes; record actual drift and update counts. This isolates an update-magnitude explanation more directly than changing rho.
3. **Neither pattern persists:** treat the current average advantage as a small, seed-sensitive outcome. Preserve the negative mechanistic result and prioritize the documented PPO-ratio-normalization fallback rather than widening a correlation sweep.

These are interpretation rules, not reward thresholds for stopping or filtering the diagnostic. A direct frozen sampler effect supports an exploration pathway but cannot by itself prove that exploration history caused the original learned-weight advantage.

## Execution scope

Reuse the pinned environment, released assets, and immutable v11 trained checkpoints. New diagnostic code needs its own versioned bundle and receipt; do not replace v11 training provenance. Save persistent outputs in a new named subdirectory under `/storage/ice-shared/cs8803dml/yluo432-drl-dppo`; environments and package caches remain node-local.

Preparation requests one NVIDIA GPU, 16 CPUs, 64 GiB, and a one-hour limit. It verifies loading and sampler parity for all 13 weight settings, builds the reference bank, checks every prefix observation and reward during replay, runs a full-horizon engineering continuation, and performs the common-state denoising probe. Its receipt records measured throughput and a per-weight runtime projection.

The dependent array contains 13 tasks, one weight setting per task, each running all three samplers. Each requests one NVIDIA GPU, 16 CPUs, 64 GiB, and a two-hour limit; at most two tasks run concurrently. The array has an `afterok` dependency on preparation and is configured to cancel if that dependency fails. It was queued together with preparation so no manual launch is needed after the checks pass. These allocation limits are ceilings, not measured runtime estimates. No new training is part of this protocol.

## Implementation and submission record

Entry point: `scripts/square_crossover.py`; array wrapper: `scripts/ice_square_crossover.sh`. Local validation in `checks/square_crossover.py` passed BC/learned checkpoint tensor checks, parity against the existing evaluator, fixed-weight covariance swaps, seeded sampling repeatability, rejection of a deliberately mismatched replay, continuation horizon/reward accounting, autoreset terminal observations, and empty-stratum handling. All 13 dispatch mappings and rejection of an invalid array index passed. Live simulator replay subsequently passed in preparation and all scientific continuations.

Before submission, all 26 input checkpoint entries, the normalization, and the resolved template configuration were hash-verified on ICE. The v12 bundle's controlled policy, covariance helper, episode metrics, and transitive dependency constraints are byte-identical to v11. The BC and six iteration-zero checkpoints are included in the denoising probe; duplicate initial weights are checked against BC and are not counted as independent replications.

- Source bundle SHA256: `e9161930bbb4deb522ad9b1a88aec76f62ccf2bfc698b459ad5f13dcb35bf6b1`.
- Input manifest SHA256: `fd025787dc177abcaaafad0adb41407c653276cf4e1c95a767948702a3413c07`.
- Array wrapper SHA256: `cc4cb864cab06ce46ea9df065931505a939c1f631bd8250a11b0d6a876fbb577`.

Persistent campaign root: `/storage/ice-shared/cs8803dml/yluo432-drl-dppo/square-crossover-v12`. Preparation writes `log/preparation`; array tasks write `log/weights/task-0` through `task-12`. The local `checks/results/square-crossover-v12/` retains the manifest, immutable source archive, and submission receipt; the scheduler registry is `checks/results/cluster-jobs.json`.

Task 0 uses BC. Tasks 1–4 use seed 0, tasks 5–8 seed 1, and tasks 9–12 seed 2. Within each seed: correlated checkpoint 10, correlated checkpoint 30, permuted checkpoint 10, permuted checkpoint 30. Each scientific receipt requires the exact preparation bank, manifest, and source-bundle hashes and verifies that actor weights remain unchanged through all sampler conditions.

At the initial post-submission queue check, preparation was pending with reason `QOSGrpGRES`; the array was pending its preparation dependency. Slurm did not publish a start estimate. These are queue states, not experiment failures.

## Completed results — December 4, 2026

Preparation took 5m53s; individual array tasks took 17m09s–24m21s. All receipts passed source, manifest, bank, checkpoint-loading, replay, and frozen-weight checks. The analysis independently verified the 627 exported input files, reconstructed success/return/timing from rewards, and reproduced saved physical-dispersion and common-metric drift summaries. Numerical results and figures are in [the crossover artifacts](../checks/results/square-screen/crossover/); the analysis entry point is `scripts/analyze_square_crossover.py`.

All 20 reference trajectories were unsuccessful before step 80. At step 200, 15 had not yet succeeded and five had already succeeded. The following acquisition comparisons average the 12 learned weight settings equally, retaining paired states and eight noise draws. BC is reported separately in the numerical artifact. Intervals use 10,000 bootstrap draws over the **20 reference reset trajectories**, jointly retaining all conditions and branch times. They condition on the saved actors and this reference-policy bank; they do not represent uncertainty over new training runs. The 12,480 continuations are not 12,480 independent starting states.

| Sampler comparison at fixed weights | Step 80 success difference, pp (95% interval) | Step 200 success difference, pp (95% interval) |
| --- | ---: | ---: |
| Permuted minus natural correlation | +0.78 (−0.83, +2.50) | +0.07 (−0.56, +0.88) |
| Stronger iid minus natural correlation | +1.04 (−0.57, +2.71) | +0.42 (−0.47, +1.45) |
| Permuted minus stronger iid | −0.26 (−1.98, +1.35) | −0.35 (−1.39, +0.56) |

Permuted versus natural noise also changes remaining return by only +1.30 / +0.05 and capped success time by −1.24 / −0.03 primitive steps at the two branch times; all corresponding paired intervals include zero. There is **no clear direct task-completion advantage from the permuted sampler on this bank**, including over the strength control. This constrains that explanation without proving sampler equivalence everywhere or ruling out different exploration histories during training.

At fixed learned weights, permutation slightly increases mean full-sequence action roughness (about 0.9% / 1.7%) and reduces mean EEF dispersion 40 steps after branching (about 1.3% / 2.9%). These are descriptive aggregate differences; their ordering alone does not measure useful exploration. All learned conditions maintain final and last-five-chunk success in the five already-successful reference states. That small, saturated stratum cannot distinguish maintenance quality here.

The common denoising probe gives a different picture from the original per-method PPO logs:

| Training seed | Natural-trained: BC-to-checkpoint-30 drift | Permuted-trained: BC-to-checkpoint-30 drift |
| --- | ---: | ---: |
| 0 | 0.9493 | 1.1253 |
| 1 | 0.9260 | 0.9794 |
| 2 | 0.7576 | 0.9384 |

These are mean `0.5 * ||(mu_checkpoint - mu_BC) / sigma||²` values on identical observations, noisy action inputs, and trainable denoising stages, using a common iid covariance metric. Permutation has **15.6% larger mean cumulative drift**, and its mean is larger in all three seeds. The increase is concentrated in later, not-yet-successful reference states; medians do not rise consistently. Adjacent checkpoint-20-to-30 drift is also not consistently larger. Thus this is a cumulative, state-dependent difference, not evidence of uniformly larger historical PPO steps or a marginal action-distribution KL.

There is a second useful qualification: with a common sampler and starting state, the **permuted-trained final weights themselves** do not retain their original from-reset advantage. Averaging the three samplers, they score 2.71 points below natural-trained weights at step 80 (interval −5.76 to +0.28), and 2.04 points below at step 200 (−4.44 to approximately 0). This is a different conditional task: the bank was generated by the original DPPO reference. It suggests investigating how learned policies reach states, rather than treating permutation as a universally better continuation controller. It does not establish state visitation as the cause.

![Frozen crossover task effects and common-metric drift](../checks/results/square-screen/crossover/crossover.png)

## Next experiment selected by these results

Prioritize **natural versus permuted training with an explicit conditional-KL budget**, all three existing training seeds and the same 2.16M interaction budget. Freeze the budget rule from existing update statistics before new training outcomes. Measure exact conditional KL under each policy's own covariance and a shared iid reference metric, actual update counts, and final task performance. Evaluate both from reset and on this unchanged continuation bank. This tests whether controlling update magnitude changes the relative result while retaining the covariance intervention; covariance-dependent gradient directions and exploration remain possible explanations.

The user subsequently authorized this six-run training ablation. It was submitted separately at **23:09 EST on December 4**, as preparation **7560735** and array **7560736**; the [KL-budget protocol](KL_BUDGET_PROTOCOL.md) records the fixed setup and status. The findings weaken direct sampler improvement and the claim that permutation simply stays closer to BC. They support testing optimization and learned state visitation next, without establishing either as causal. PPO ratio normalization remains the complementary fallback in [the research plan](RESEARCH_PLAN.md).
