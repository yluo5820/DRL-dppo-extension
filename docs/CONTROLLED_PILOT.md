# Weak-correlation learning pilot

Decision recorded December 2, 2026, before seeing controlled learning outcomes. The frozen-policy results select rho=0.1 as the least disruptive correlated candidate among those tested. They do not establish beneficial exploration or improved learning.

## Implementation and scope

`experiments/correlated_ppo.py` subclasses the released PPO model; upstream tracked source remains unchanged. Each reverse transition has covariance sigma_t^2 * scale^2 * (C_time tensor I_action), with C_ij=rho^|i-j|. Initial latents remain iid. Fresh innovations are drawn at each reverse stage and environment decision. Correlation covers all 20 reverse stages; only the last ten mean-network stages are trained.

Cholesky innovation terms sum to the exact joint Gaussian transition log density. They are conditional factors, not marginal coordinate densities. Both stochastic innovation clipping and coordinate log-density clipping are removed for every controlled arm. Predicted denoising means retain the original clipping; sampled final transitions are not clipped. Sampling/scoring variance floors must agree; the implementation rejects unsupported final clipping, DDIM, learned variance, annealing, and reward horizons shorter than the chunk.

The surrogate ratio is exp((log p_new-log p_old)/28), preserving the released code's normalization for four actions times seven coordinates. It is a tempered PPO surrogate, not an ordinary full joint likelihood ratio. This choice isolates the covariance comparison from a new clipping-scale experiment. The unchanged upstream baseline remains a separate reference.

Common low-noise upstream evaluation is used for every trained arm. Thus evaluation tests the learned mean policy under a shared sampler; it does not measure the success rate of each arm's high-noise training policy. Training rollout returns and the frozen diagnostics provide additional context.

## Four arms

| Arm | rho | Ordering | Innovation scale |
| --- | ---: | --- | --- |
| iid | 0 | independent | 1 |
| correlated | 0.1 | action time | 1 |
| permuted | 0.1 | permutation [0,2,1,3] | 1 |
| scaled | 0 | independent | frozen calibration selection |

The permutation preserves covariance spectrum, trace, determinant, marginal variances, and variance of the sum of innovations. The scaled arm tests whether the observed physical dispersion increase can be explained by independent noise strength. Neither control by itself removes the change in optimization geometry.

## Calibration fixed before training

Use the released BC checkpoint and conditional EEF endpoint variance after 40 physical steps. Select the iid scale minimizing the absolute log ratio to the correlated arm's mean variance on 20 starting states with eight noise repeats. Grid: 1, 1.025, 1.05, 1.075, 1.10, 1.15. Calibration reset seeds: 280000–280019; noise seed base: 290000. Initial states and underlying white draws are paired across conditions. Rewards are saved but not used for selection.

Freeze the selection, then evaluate all four arms on 40 fresh starting states, 12 repeats, reset seeds 380000–380039, noise seed base 390000. Report the variance ratio and a paired-start bootstrap interval. Require the scaled/correlated point estimate to be within 15% before launching training. This is an approximate local match, not statistical equivalence; it need not remain matched as the policy learns. Failure of this gate requires inspection, not silent tuning on the validation states.

Calibration runs on CPU; pilots run on GPU. Both use the same sampler distribution but need not generate bitwise-identical draws. Record this limitation and hardware for each run.

## Learning budget and evaluation

One seed (0) per arm. Start from the same released BC state_5000 checkpoint. Keep 50 environments, 300 decisions per rollout, four primitive actions per decision, ten optimization epochs, and all released optimizer/advantage settings. Run iterations 0–30, including evaluations at 0,10,20,30: 27 training rollouts = 1,620,000 primitive training interactions. This includes the released critic warmup. Retain the original 151-iteration scheduler cycle, so these are comparable to the baseline's prefix. Save checkpoints at 0,10,20,30, with no reward-based checkpoint selection.

After checkpoint verification, evaluate state_30 on 200 complete episodes using seed 10000, matching the baseline's held-out evaluation setting. Reusing evaluation seeds helps comparisons; trajectories will diverge. The four interim evaluations use the released loop's training-seeded stream and are exploratory learning-curve measurements. A one-seed pilot cannot establish a reliable method improvement; repeat informative comparisons with additional training seeds before such a claim.

## Verification and diagnostics

`checks/correlated_ppo.py` checks sampler parity with frozen diagnostics, joint densities and gradients against MultivariateNormal, iid reduction to coordinate Normals, unchanged-policy ratios, actual actor updates, analytic conditional KL against MultivariateNormal, and checkpoint reload sampling parity. Existing upstream sampler and evaluation checks still pass.

The CPU gate then runs three small PPO update iterations per arm, verifies finite weights, all frozen base tensors, changed fine-tuned tensors, and two complete common-sampler reload episodes. It calibrates only after those gates pass. The preparation campaign must report success before a pilot can run.

`update-diagnostics.jsonl` records per-iteration averaged tempered approximate KL, clipping fraction, mean squared unnormalized joint log ratio, parameter distance from the pretrained actor, and the last minibatch's actor gradient norm. Every tenth minibatch also computes exact conditional KL(old || current) from a frozen rollout-policy parameter snapshot, grouped by reverse training stage. These are measurements during optimization, not a final-update KL or the marginal action KL. Snapshot evaluation consumes no extra random draws. Counts are saved for auditing.

Interpret success/return curves together with these update metrics. If an apparent learning advantage coincides with substantially different KL, report that ambiguity and test drift calibration before calling it an exploration benefit. A larger physical spread with worse learning is a valid result. Keep the ratio-normalization fallback in the main research plan.

## Execution

Immutable v10 source bundle SHA256: `fe6c9aea8bd2031574464c879d108c6366bf4e8e6b39f8ae6dc5aed30ddcf225`. CPU preparation job: `7474914`. Live status and later job IDs belong in `checks/results/cluster-jobs.json`; submission is not completion.

GPU array `7475025` is submitted with dependency `afterok:7474914`. Task IDs 0–3 map to iid, correlated, permuted, scaled, with at most two pilot allocations at once. Each requests one NVIDIA GPU, 16 CPUs, 64 GiB, and four hours. Dependency failure automatically cancels the array; the runner also requires a successful preparation receipt.

Preparation completed successfully in 13m15s. Every arm preserved all 12 base tensors and updated all 12 fine-tuned tensors; all reload checks passed. Selected scale: **1.075**. On validation starts, scaled-iid / correlated EEF variance was **1.0321**, paired-start bootstrap 95% interval **[1.0118, 1.0623]**. Ordinary iid / correlated was **0.8455 [0.7900, 0.8843]**. Permuted / correlated was **1.0290 [1.0061, 1.0624]**. The calibrated control is substantially closer, although it is not exactly equivalent. These intervals describe this frozen policy and sampled starts, not training-seed uncertainty.

All four pilots completed successfully on December 2, 2026; checked December 3. Final 200-episode evaluation success at 1.62M training interactions: iid 96%, correlated 98.5%, permuted 98%, scaled iid 98.5%. Every training/checkpoint/evaluation gate passed. These are single-training-seed outcomes; learning-curve and policy-drift analysis remain before method conclusions. Calibration evidence and the figure are mirrored under `checks/results/cluster/log/controlled-prep-v10/calibration`; completed learning artifacts are under `checks/results/cluster/log/controlled-pilot-v10-s0`.
