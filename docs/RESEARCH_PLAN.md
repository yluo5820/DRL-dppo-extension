# DPPO research plan

Updated December 5, 2026. This project studies how diffusion policies should be adapted for reinforcement learning, using DPPO as the starting point. The plan brings together the overall research goals, completed findings, and examples of independent future directions. **Yiran’s correlated-noise investigation is complete at the stated scope.** Read the [final report](FINAL_REPORT.md), [shareable PDF](../output/pdf/dppo-correlated-noise-final-report.pdf), and [paper-to-run baseline comparison](BASELINE_COMPARISON.md).

The course goal is to reproduce DPPO fine-tuning, make a motivated modification, and explain its effects. A well-supported negative result is a valid outcome. The project prioritizes a clear RL question and discriminating experiments over a large benchmark sweep.

## Concrete question, current answer, and stopping point

The operational question is: **At a fixed environment-interaction budget, does correlating denoising noise across the four executed action positions make DPPO exploration more useful than simply increasing independent noise, and does preserving the natural temporal order help?** This bounds the broader motivation below. We are not trying to find a winning correlation setting, quantify all randomness in a diffusion policy, or explain every small seed-dependent score difference.

The current answer is a scoped negative result: **in the tested Can pilot and three-seed Square regime, natural within-chunk correlation has not demonstrated a consistent benefit beyond physically calibrated stronger iid noise.** Square retains substantial task headroom. On Square, the final-success difference is only +0.07 percentage points on average, while return and learning-curve area favor stronger iid. Frozen sampler swaps on the shared reference-state bank also show no clear direct benefit. The controls do not prove equivalence or exclude smaller benefits, other states, tasks, horizons, correlation strengths, or coupling between separate decisions.

There are positive findings to explain: equal injected variance does not imply equal physical exploration; the modification changes actions and learned policies despite similar success; more spread does not guarantee more task success; and changing covariance changes both sampling and PPO gradient weighting. The permutation has a modest, uncertain average lead, whose causal explanation is not established. The tested local KL cap reduced performance and actor work; it did not cleanly equalize all optimization effects.

**The central claim assessment and report are complete.** The paper-to-run baseline comparison documents close descriptive agreement with Figure 5's overlapping curve prefixes and the differences in evaluation, pretraining provenance, and training duration. A fully causal explanation of permutation's small lead is outside the completion criterion. There is no performance threshold or required positive result. Broader parameter sweeps, extra tasks, and the fallback directions below are future projects rather than prerequisites for finishing this one.

One optional final six-run actor-count control could clarify the KL side experiment. Its fixed design and outcome-dependent interpretations are recorded in the [KL-budget report](KL_BUDGET_PROTOCOL.md#one-bounded-optional-control). It is not launched, and the correlated-noise conclusion does not depend on running it. If chosen, finish that one control and close the mechanism branch even if the result remains mixed.

## Overall plan

1. **Reproduce the baseline.** Reuse the official DPPO implementation, establish a working training and evaluation environment, and reproduce fine-tuning from released behavior-cloning checkpoints.
2. **Analyze the mechanism.** Trace how randomness in denoising changes action distributions, physical exploration, task behavior, and PPO updates. Use those measurements to distinguish competing explanations for learning results.
3. **Test motivated modifications.** Start with temporal noise structure, compare against controls that separate structure from strength, and explain both improvements and failures. Other method questions can build on the same baseline and evaluation framework.

The initial experimental scope is state-observation MLP policies on Can and Square. All five Square methods have completed training seeds 0, 1, and 2, the frozen covariance crossover has completed, and all six KL-budget follow-ups finished December 5 at **08:11 EST**. The actor-count analysis, paper-to-run comparison, and final synthesis are also complete. Broader benchmarks and complete BC pretraining are later extensions.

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

We reuse the [official code](https://github.com/irom-princeton/dppo), pinned at `cc7234ad7ff39a8f32de3af903606723a16f0648`. Can and Square are published Robomimic benchmarks in the DPPO paper, including Figure 5. The reproduction starts from released BC checkpoints; it does not reproduce BC pretraining. Our completed Can run replicates one released-code fine-tuning configuration. The completed [baseline comparison](BASELINE_COMPARISON.md) aligns its logged prefix and the three Square baseline prefixes with approximate Figure 5 readings; it does not establish exact paper replication. Additional Can seeds are outside the completed scope. Linux simulator, PPO update, checkpoint loading, and evaluation checks have passed. One full Can baseline and four shorter controlled Can runs completed, all with training seed 0.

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

See [the full Can analysis](CAN_PILOT_ANALYSIS.md) and [the numerical summaries and plots](../checks/results/controlled-analysis/) for the evidence. The earlier [research notes](RESEARCH_NOTES.md) contain the frozen results, derivations, and literature review.

## Square screen and richer Can evaluation

All seed-0 Square runs and both tasks’ checkpoint audits completed successfully. The starting Square BC checkpoint scored 41% on its 200-episode evaluation. After 2.16M training interactions per method, the common 500-episode checkpoint-30 audit gave:

| Square method | Success | Mean episode return | Normalized learning-curve area |
| --- | ---: | ---: | ---: |
| Original DPPO | 75.6% | 154.054 | 55.67% |
| Controlled iid | 74.0% | 150.882 | 56.58% |
| Correlated rho 0.1 | 74.6% | 144.678 | 56.25% |
| Permuted rho 0.1 | 77.4% | 158.538 | 58.00% |
| Iid amplitude 1.1 | 73.2% | 152.456 | 56.58% |

The curve area uses four evaluations on the original training stream; the 500-episode audit uses a separate, explicitly paired cohort. These cohorts should not be pooled. Square has substantial remaining headroom, but correlation has not shown a clear advantage: its final success is 1.4 percentage points above stronger iid, with a paired episode-bootstrap interval of −3.4 to +6.2 points, while its return and learning-curve area are lower. The permutation leads this seed’s final success and curve area.

Correlation has a large early end-of-update KL spike: its maximum update mean is 1.194 nats at iteration 3, versus 0.359 for stronger iid. Its average update mean is 0.122 versus 0.078. These are transition KLs on each arm’s own rollout states, not marginal action KL or evidence that the spike caused a performance difference.

The richer Can audit gives 490/500 successes for correlation and 491/500 for stronger iid. Only two failed episodes overlap, demonstrating different failure cases despite nearly equal aggregate scores. Their return and timing differences remain small: correlation gains 2.58 reward and reaches success 2.24 steps sooner on the capped all-episode measure, with paired intervals including zero for both differences.

The [screening results](../checks/results/square-screen/analysis.json) include checkpoint summaries, paired comparisons, learning curves, and KL summaries for seed 0. Their episode-level intervals describe those fixed policies; the completed training replications are summarized below.

## Completed three-seed Square comparison

All five methods completed training seeds 0, 1, and 2, including the 500-episode audits at checkpoints 10, 20, and 30. Each run uses 2.16M training interactions. Final Square success is:

| Method | Seed 0 | Seed 1 | Seed 2 | Three-seed mean |
| --- | ---: | ---: | ---: | ---: |
| Original DPPO | 75.6% | 74.0% | 74.4% | 74.67% |
| Controlled iid | 74.0% | 70.8% | 72.2% | 72.33% |
| Correlated noise | 74.6% | 74.4% | 78.2% | 75.73% |
| Permuted correlation | 77.4% | 78.6% | 76.2% | 77.40% |
| Stronger iid | 73.2% | 79.6% | 74.2% | 75.67% |

Correlation's final-success differences versus stronger iid are **+1.4, −5.2, and +4.0 percentage points**, averaging just **+0.07 points**. Its mean normalized learning-curve area is lower, **57.36% versus 58.33%**, and its mean episode return is lower, **154.47 versus 159.12**. There is no consistent performance benefit over the strength control. Square retains substantial task headroom, so saturation alone cannot explain this finding.

The permutation has the highest mean final success, 77.40%, but loses to natural ordering in seed 2. Its mean learning-curve area, 58.17%, is slightly below stronger iid. These descriptive results motivate analyzing covariance orientation and PPO update geometry; they do not establish a reliable winning method from three seeds. Seed 0 was the initial screen, while seeds 1 and 2 were the prespecified replications. Evaluation episodes reuse the same cohort and are not additional independent training seeds.

Large conditional-KL updates also vary by seed. The largest update means for correlated / permuted / stronger iid are 1.194 / 0.237 / 0.359 in seed 0, 0.614 / 0.903 / 0.154 in seed 1, and 0.287 / 0.196 / 0.256 in seed 2. The seed-0 correlation spike does not recur at that magnitude. These measurements use each policy's own states and covariance, so they do not isolate a causal optimization effect. The [replication summary](../checks/results/square-screen/replication-progress.json) contains per-seed curves, checkpoint scores, returns, and KL summaries.

Seed 2 was interrupted by infrastructure failures. Original DPPO finished training and checkpoint verification, but evaluation could not create its output directory because of a scratch file quota. IID could not save its final checkpoint; the other three tasks failed before training began. Recovery array **7537507** completed on **December 4 at 12:26:55 EST**, evaluating the intact original-DPPO checkpoints and rerunning the four remaining methods with the same source, settings, and seed. All six tasks exited successfully; all checkpoint audits passed. Recovery outputs use the existing course shared storage, and all original records are preserved.

## Completed frozen covariance crossover

Preparation **7553968** and all 13 tasks of array **7553969** completed on December 4, with the last task finishing at **21:04:38 EST**. All 39 conditions and **12,480 continuations** passed replay, provenance, and unchanged-actor verification. The bank contains 20 reference reset trajectories sampled at steps 80 and 200; acquisition comparisons use 20 and 15 not-yet-successful states, respectively.

Holding weights and starting states fixed, permuted versus natural noise changes mean acquisition success by **+0.78 points at step 80** (95% paired reset-bootstrap interval −0.83 to +2.50) and **+0.07 at step 200** (−0.56 to +0.88). Stronger iid changes it by +1.04 and +0.42 points. There is no clear direct sampler advantage over the strength control. The intervals condition on the saved policies and reference-bank construction, not new training seeds.

On shared observations and noisy action inputs, permuted-trained final policies have **15.6% greater mean BC-to-checkpoint drift** under one common iid metric; the mean is higher in all three seeds. The difference is concentrated in later unsuccessful states and is not consistent in the median or final checkpoint interval. This challenges a simple “permutation stays closer to BC” account but does not reconstruct historical PPO updates.

The original from-reset advantage also fails to carry over to final learned weights on the common continuation bank: averaged over the three samplers, permuted-trained weights score 2.71 / 2.04 points below natural-trained weights at steps 80 / 200. These conditional comparisons are bank-dependent and uncertain; they motivate examining learned state visitation alongside optimization. See [the full crossover results and protocol](SQUARE_CROSSOVER_PROTOCOL.md#completed-results--december-4-2026) and [numerical evidence](../checks/results/square-screen/crossover/analysis.json).

## Completed KL-budget experiment

Preparation **7560735** and all six tasks of array **7560736** passed, including all evaluations, budget checks, and **11,520 frozen continuations**. The shared 0.05-nat cap was selected from the median of 156 completed v11 update measurements before the follow-up ran. Each new run retained the 2.16M environment-interaction budget.

| Method | Original three-seed success | With KL budget | Change |
| --- | ---: | ---: | ---: |
| Natural correlation | 75.73% | 66.20% | −9.53 points |
| Permuted correlation | 77.40% | 68.20% | −9.20 points |

All six capped runs score below their corresponding uncapped runs. Learning-curve area and return also decline for both methods. Permutation's capped seed differences are 0, +7.2, and −1.2 points: a +2.00-point mean, with a fixed-policy paired-reset interval of −0.93 to +4.87. The change from its original +1.67-point mean advantage is small and uncertain. This intervention did not improve performance or clearly change the relative ordering.

The constraint works on its enforcement bank, with mean KL about 0.045 for both arms. It retains only **38.4% / 46.5%** of the original actor proposals for natural/permuted, while preserving critic work. Final common-input departure from BC falls about 28–29% for both methods. Drift outside the enforcement bank and the number of accepted actor steps remain different, so this is not a clean equalization of all optimization effects. Lost performance is consistent with restricted adaptation, but the experiment does not isolate fewer actor steps as its sole cause.

The new continuation tests again show no clear direct sampler advantage: swapping natural for permuted noise changes success by −0.26 / +0.28 points at branch steps 80 / 200, with paired intervals including zero. See [the complete KL-budget report](KL_BUDGET_PROTOCOL.md#completed-results--december-5-2026) and [numerical analysis](../checks/results/square-screen/kl-budget/analysis.json). No additional training has been submitted.

The saved-run actor-count analysis finds a descriptive correlation of **0.86** between retained updates and final success, but only **0.59** with change from each run's own uncapped baseline; removing the worst natural run reduces the latter to **0.13**. Five of six runs stop on the first proposal of their first actor-learning round. Mean success is already 8.17 points below uncapped at checkpoint 10. This supports restricted adaptation as a plausible contributor, but the guard chooses counts from policy behavior, so counts are not an independent causal intervention. Final distance from BC also fails to order the losses. See [the detailed analysis](KL_BUDGET_PROTOCOL.md#actor-update-analysis--december-5-2026) and [numerical evidence](../checks/results/square-screen/kl-budget/update-count-analysis.json).

## Completion record and optional next work

The [completed mechanism analysis](SQUARE_MECHANISM_ANALYSIS.md) finds 12–20% lower mean early physical spread under permutation, despite its higher average final score. Its full trajectories are usually smoother, but its injected noise is rougher and its final-policy first actions are not smoother on common states. Smaller average PPO drift also fails to explain all seeds. Crucially, all 7,200 saved short exploration branches have zero reward: their dispersion cannot establish usefulness near task completion.

1. **Paper-to-run comparison completed.** Figure 5/Table A7 is the nearest setting match. At 1.62M interactions Can reaches 98% on the training stream; at 2.16M Square averages 72.83%, close to the image-read reference values. The separate 74.67% Square audit mean is not substituted for its training-stream score. The comparison records all provenance, evaluation, and scope qualifications.
2. **Final research narrative completed.** The [report](FINAL_REPORT.md) presents the motivation, strength/ordering controls, three-seed learning result, frozen crossover, KL limitation, claim boundaries, and reproducible evidence. Its PDF is the shareable version. No further training is required to complete the stated investigation.
3. **Only if independently pursuing the KL side question, run one fixed actor-count control.** Use 85 full actor steps per learning round, no KL guard, both orderings and three seeds, preserving critic work and interaction budget. It remains proposed only. Stop after those six valid runs regardless of outcome; no follow-on sweep is required. This is optional future work, not an outstanding part of the final report.

Each replication retained the 200-episode final evaluation and 500 paired episodes at checkpoints 10, 20, and 30, with the same evaluation seeds as seed 0. Array **7525344** completed seed 1; array **7537507** completed seed-2 recovery. Those training runs and the subsequent frozen crossover are complete. Exact training settings and execution records are in [the Square and audit protocol](SQUARE_AND_AUDIT_PROTOCOL.md).

Run technically valid experiments through unfavorable or inconclusive performance. Calibration quality is recorded rather than used to select favorable results. Long full-budget Can repeats and broad rho sweeps are lower priorities.

## Examples of potential future directions

These ideas were discussed but are not being pursued as separate methods in the current study. They are examples for a teammate's independent direction or a later project, with possible starting experiments and relevant prior-work overlap. PPO ratio normalization remains the closest fallback; a negative correlation result does not automatically trigger that project or postpone the current study's completion.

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
| Shared-state continuation and drift analysis | `scripts/square_crossover.py`, `scripts/analyze_square_crossover.py`, `checks/results/square-screen/crossover/` |

Downloaded assets, checkpoint weights, private cluster access notes, and raw run logs stay outside Git. Obtain released assets through the preparation command in the README. Existing trained weights and full run evidence remain in Yiran's local/cluster workspace; coordinate access separately when reusing those exact policies.
