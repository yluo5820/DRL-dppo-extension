# DPPO research plan

Updated December 3, 2026. This project studies how diffusion policies should be adapted for reinforcement learning, using DPPO as the starting point. The plan brings together the overall research goals, completed findings, current experiments, and examples of other potential directions. **Yiran’s current focus is the correlated-noise exploration study.**

The course goal is to reproduce DPPO fine-tuning, make a motivated modification, and explain its effects. A well-supported negative result is a valid outcome. The project prioritizes a clear RL question and discriminating experiments over a large benchmark sweep.

## Overall plan

1. **Reproduce the baseline.** Reuse the official DPPO implementation, establish a working training and evaluation environment, and reproduce fine-tuning from released behavior-cloning checkpoints.
2. **Analyze the mechanism.** Trace how randomness in denoising changes action distributions, physical exploration, task behavior, and PPO updates. Use those measurements to distinguish competing explanations for learning results.
3. **Test motivated modifications.** Start with temporal noise structure, compare against controls that separate structure from strength, and explain both improvements and failures. Other method questions can build on the same baseline and evaluation framework.

The initial experimental scope is state-observation MLP policies on Can and Square. The immediate priority is to finish the current comparison and identify which effects merit replication. Broader benchmarks and complete BC pretraining are later extensions.

## Current direction and hypothesis

**How much of the randomness inside a diffusion policy becomes useful exploration in the environment, and does its temporal structure matter?**

DPPO treats the denoising chain as part of an augmented Markov process and applies PPO through tractable transition likelihoods. Our change correlates Gaussian noise across the four physical-time action positions within each predicted action chunk. Sustained perturbations might move the robot into useful new states; they might also amplify displacement or interfere with precise corrections.

The covariance is `C[i,j] = rho^abs(i-j)`, independently for each action coordinate. Current fine-tuning uses `rho = 0.1`. Noise is sampled afresh at each reverse-diffusion stage and each environment decision; the initial latent remains iid. This intervention does not couple separate action chunks. The denoiser architecture and starting behavior-cloning checkpoint stay fixed across arms.

The active comparison includes:

| Arm | Purpose |
| --- | --- |
| Original released DPPO | Reproduction reference |
| Controlled iid Gaussian | Matches the modified sampler's likelihood conventions |
| Correlated noise | Tests the proposed within-chunk temporal structure |
| Permuted correlation | Preserves covariance spectrum, trace, determinant, and sum variance while changing temporal ordering; permutation `[0,2,1,3]` |
| Stronger iid noise | Matches physical exploration strength as closely as the frozen calibration permits |

The four controlled arms use unbounded Gaussian innovations with matching covariance in sampling and likelihood scoring. They retain DPPO-style division of the joint log-ratio by `4 × 7 = 28`, while removing coordinate log-probability clamps. Original DPPO remains unchanged. Evaluation uses a common original low-noise sampler, so the main outcome is what training learned. Separate stochastic probes measure each policy's actual training-time exploration.

The current study covers within-chunk correlation, the permutation control, physical-strength calibration, frozen denoising-noise probes, Can/Square learning comparisons, and KL/behavior diagnostics needed to interpret those comparisons. These define the scope of the active work; additional directions can reuse its infrastructure while investigating a different mechanism.

## What is complete and what we learned

We reuse the [official code](https://github.com/irom-princeton/dppo), pinned at `cc7234ad7ff39a8f32de3af903606723a16f0648`. The reproduction starts from released BC checkpoints; it does not reproduce BC pretraining. Linux simulator, PPO update, checkpoint loading, and evaluation checks have passed. One full Can baseline and four shorter controlled Can runs completed, all with training seed 0.

| Can run | Training interactions | Final successes | Mean episode return |
| --- | ---: | ---: | ---: |
| Original DPPO full run | 8.10M | 197/200 | 205.390 |
| Controlled iid | 1.62M | 192/200 | 167.295 |
| Correlated rho 0.1 | 1.62M | 197/200 | 173.325 |
| Permuted rho 0.1 | 1.62M | 196/200 | 173.490 |
| Iid amplitude 1.075 | 1.62M | 197/200 | 170.430 |

At the **same 1.62M budget**, the original DPPO training-loop evaluation already reaches 98% success. Correlated and stronger iid noise have identical normalized learning-curve area, **89.67%**, over the four recorded evaluation points. They cross during learning, so equal area does not mean identical curves. These are single-seed findings; no temporal-correlation advantage has been established.

The matching 197/200 counts do not mean the intervention is a no-op: all 12 actor tensors differ between correlated and stronger iid, and their actions differ under shared states and noise. Binary success is nearly saturated on Can. Completion timing, maintenance of success, and which episodes fail may still distinguish the policies.

The frozen-policy experiments give a useful mechanism result. Holding injected coordinate variance constant did not hold physical exploration constant. Correlation at rho 0.5 roughly doubled physical spread and substantially reduced frozen success. Rho 0.1 changed exploration more modestly. Independent noise at 1.075 amplitude matched weak correlation's frozen end-effector spread within about 3.2% on fresh validation starts. Thus increased exploration strength is a serious alternative explanation for apparent correlation gains.

Mean within-update conditional KL is about 20% higher for correlation than stronger iid, driven partly by occasional spikes; both arms have spikes. These measurements concern denoising transitions on each arm's own visited states. They do not establish that optimization drift caused a performance difference.

See [the full Can analysis](CAN_PILOT_ANALYSIS.md) and [the numerical summaries and plots](../checks/results/controlled-analysis/) for the evidence. The earlier [research notes](RESEARCH_NOTES.md) contains the frozen results, derivations, and literature review.

## Planned next experiments

Yiran’s next steps are listed below. The Can audit and Square batch have been submitted. The recorded December 3 queue check found the first two Can audit tasks running, Square preparation waiting for CPU resources, and Square training waiting on that preparation. Job identifiers and exact settings are in [the Square and audit protocol](SQUARE_AND_AUDIT_PROTOCOL.md); these are execution snapshots, not completed Square results.

1. **Audit saved Can policies.** Evaluate checkpoints 10, 20, and 30 from each controlled run on 500 explicitly paired episodes. Save episode identities, return, time to first success, later loss of success, action roughness, and end-effector motion. Add repeated-start stochastic probes to check whether physical dispersion matching survives learning. This uses existing checkpoints rather than new Can training.
2. **Run five Square arms.** Original DPPO plus the four controls each receive 31 iterations, or 2.16M training interactions. Preserve the original 201-iteration learning-rate schedule, recalibrate iid amplitude on Square, and collect richer checkpoint evaluations from the start. Square is motivated by its exploration sensitivity and precision demands, rather than an assumption that a harder task guarantees a gain.
3. **Measure update endpoints.** For controlled Square runs, record exact conditional KL after each complete PPO update, including median, p95, p99, and maximum. The sampled transition bank is fixed within an update and changes with the next rollout; it is not a shared cross-arm bank.
4. **Replicate the informative comparison.** After the screen, prioritize seeds 1 and 2 for correlated versus calibrated iid, adding the permutation when testing a temporal-order claim. If optimization drift remains a plausible explanation, add a targeted KL-calibrated ablation rather than a broad hyperparameter sweep.

Run technically valid experiments through unfavorable or inconclusive performance. BC success and calibration quality are measured outcomes, not performance thresholds that cancel the Square study. A calibration mismatch is retained in the analysis. Long full-budget Can repeats and broad rho sweeps are lower priorities.

## Examples of potential future directions

These ideas were discussed but are not being pursued as separate methods in the current study. They are examples of how the broader project could develop, with possible starting experiments and relevant prior-work overlap. PPO ratio normalization remains the most immediate fallback or complementary analysis.

| Direction | RL motivation and first useful experiment | Status and overlap |
| --- | --- | --- |
| **PPO ratio normalization** | Compare coordinate-mean and joint log-ratio reductions with iid noise, a fixed checkpoint, and fixed action horizon. If `D=28`, then `R_mean = R_joint^(1/D)`. Calibrate clipping and gradient/update scale; compare measured KL and learning rather than reusing identical numerical clip values uncritically. | **Closest complementary direction.** Our original fallback; current correlation runs deliberately keep the reduction fixed. Connects to course L5 and L16. |
| **Denoising trust-budget analysis** | Study where drift accumulates along the denoising chain and whether a fixed total update budget should be allocated differently across stages. Start with a frozen rollout bank and joint conditional KL before adding a budget schedule. | Complementary to exploration; existing KL logging is reusable. [TruDi](https://arxiv.org/abs/2606.15260) already studies trajectory-level constraints, so a generic trust-region replacement has overlap. |
| **Execution-aware diffusion** | Distinguish actions that will execute before the next observation from provisional future actions. Test per-position noise or causal denoising when prediction horizon exceeds execution horizon. | Larger scope: our current horizon equals the executed chunk, so this needs a different setup and possibly pretraining. [Diffusion Forcing](https://papers.nips.cc/paper_files/paper/2024/hash/2aee1c4159e48407d68fe16ae8e6e49e-Abstract-Conference.html) is relevant machinery. |
| **Critic-free variance reduction** | Use repeated branches from the same simulator state to construct group baselines and examine policy-gradient variance. Count all extra environment interactions when comparing learning. | A distinct estimator question linked to L2/L3/L16. Branching infrastructure is reusable; exact shared-state continuation and interaction accounting require work. |
| **Denoising credit assignment** | Test whether intermediate denoising information improves advantage estimates, with a focused estimator-variance or bias question. | DPPO already ablates a denoising-state critic, and [DIA](https://arxiv.org/abs/2609.12245) uses intermediate advantages. A generic denoising-aware critic would repeat existing work. |
| **Adaptive denoising computation** | Spend more policy computation on difficult decisions; evaluate return against denoising calls or wall time. | [D3P](https://arxiv.org/abs/2508.06804) directly explores state-aware computation. A narrower control-criticality question is needed. |
| **RL-specific stochastic flow policies** | Study how stochastic transitions support tractable PPO likelihoods and useful exploration in a flow policy. | [ReinFlow](https://arxiv.org/abs/2505.22094) already supplies learnable stochasticity; [FPO](https://arxiv.org/abs/2507.21053) explores flow-policy gradients. A plain diffusion-to-flow substitution is not our preferred contribution. |
| **Steering initial noise or coupling planning chunks** | Adapt a frozen generator through its latent input, or preserve coherence between successive planning decisions. | [DSRL](https://arxiv.org/abs/2506.15799) and [MCDC](https://arxiv.org/abs/2611.15585) occupy closely related directions. Cross-chunk coupling is distinct from our implementation but closely related to the current temporal-structure question. |

Generic learnable variance or entropy schedules were also considered; [AdaEnt](https://openaccess.thecvf.com/content/ICCV2025/papers/Yan_Entropy-Adaptive_Diffusion_Policy_Optimization_with_Dynamic_Step_Alignment_ICCV_2025_paper.pdf) is adjacent prior work in image generation. Representation regularization has the existing [D²PPO](https://arxiv.org/abs/2508.02644) follow-up. Neither is an active branch here.

Correlated noise itself has prior art, including [Colored Noise in PPO](https://arxiv.org/abs/2312.11091) and [Kolmogorov Regression for Robust Diffusion Policies](https://arxiv.org/abs/2606.18186). Our contribution is the DPPO-specific mechanism study and controls. The related-work list reflects the earlier project review, not a novelty guarantee for the potential extensions.

## Shared experimental framework

Each additional direction can reuse the pinned upstream checkpoint, task configuration, common evaluation sampler, and environment. Keep its implementation and run outputs separate and change one method factor at a time. For example, a ratio-normalization study should start with iid noise to isolate normalization from covariance effects.

The final report can connect the baseline reproduction, mechanism analysis, and modifications through a shared question: what makes diffusion-policy optimization effective? Each investigated direction should have its own hypothesis, controlled comparison, results, and failure analysis. Combining modifications is a later experiment after their individual effects are understood.

| Reusable component | Location |
| --- | --- |
| Setup and entry points | [README](../README.md), [environment notes](../environment/README.md), `scripts/setup_upstream.py`, `scripts/experiment.py` |
| Controlled policy and covariance | `experiments/correlated_ppo.py`, `experiments/noise.py` |
| Frozen exploration and calibration | `scripts/frozen_diagnostics.py`, `scripts/calibrate_noise.py` |
| Training and evaluation campaigns | `scripts/controlled_campaign.py`, `scripts/audit_checkpoints.py` |
| Episode-level behavior measurements | `experiments/episode_metrics.py` |
| Model and likelihood checks | `checks/correlated_ppo.py`, `checks/eval_loading.py`, `checks/episode_metrics.py` |
| Completed learning analysis | `scripts/analyze_controlled.py`, `scripts/compare_pilot_policies.py`, `checks/results/controlled-analysis/` |

Downloaded assets, checkpoint weights, private cluster access notes, and raw run logs stay outside Git. Obtain released assets through the preparation command in the README. Existing trained weights and full run evidence remain in Yiran's local/cluster workspace; coordinate access separately when reusing those exact policies.
