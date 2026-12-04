# Next experiment: covariance crossover at fixed weights and states

Proposed December 4, 2026, after the [three-seed mechanism analysis](SQUARE_MECHANISM_ANALYSIS.md). This protocol is prepared for implementation; it has not been submitted or run.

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

Record task success, remaining episode return, capped time to first success after branching, success maintenance, EEF dispersion at fixed offsets, action roughness, and action saturation/clipping statistics. Report task-quality changes alongside physical dispersion; do not equate lower or higher dispersion with useful exploration. Use within-checkpoint sampler contrasts as the primary comparison. Report checkpoint origin, training seed, checkpoint age, and branch time separately before any aggregate.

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

Use one NVIDIA GPU, 16 CPUs, and 64 GiB initially. Run a small replay/sampler/loading smoke, then use measured continuation throughput to size the allocation for the frozen experiment. The 39-condition matrix is the fixed scientific scope; no new training is part of this protocol. Runtime is not yet measured and no completion date is implied.
