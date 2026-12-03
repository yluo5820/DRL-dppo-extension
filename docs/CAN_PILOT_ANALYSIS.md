# Can learning and KL analysis

Analysis date: December 3, 2026. Primary evidence: the completed seed-0 cluster runs, their resolved configurations, learning logs, update diagnostics, final evaluation files, and saved model checkpoints. Background: the DPPO paper. This is a research-progress analysis, not evidence of a statistically established method improvement.

The follow-up proposed in Part 3 has since been implemented and submitted as Can checkpoint audits plus **five** Square arms, including original DPPO. The current [execution protocol](SQUARE_AND_AUDIT_PROTOCOL.md) supersedes the earlier four-arm proposal and performance gate below. Use [the research plan](RESEARCH_PLAN.md) for the overall direction, next experiments, and potential extensions.

## Part 1: What the experiments teach

The intervention changes the temporal covariance of noise inside each action chunk. The question is whether this makes exploration more useful for learning, beyond simply increasing its physical strength. The controlled implementation and physical calibration worked, and all runs learned successfully. However, correlation does not outperform the calibrated independent-noise control on our coarse learning-curve average or final success count. Can becomes nearly solved quickly, and differences in PPO update geometry complicate causal interpretation. A useful next study should measure early learning and behavior more precisely, then test a task where exploration is more consequential.

### Compare equal interaction budgets

The following evaluations are the original training-loop evaluations, using the same seed and evaluation protocol across arms. They are distinct from the final held-out evaluation. Every arm starts at 67% on this stream. There is one training seed per arm.

| Arm | Success at 0.54M interactions | At 1.08M | At 1.62M | Normalized success-curve area, 0–1.62M |
| --- | ---: | ---: | ---: | ---: |
| Released DPPO | 86.5% | 92.5% | 98.0% | 87.17% |
| Matched iid | 88.5% | 93.5% | 97.0% | 88.00% |
| Correlated rho=0.1 | 90.0% | 96.5% | 98.0% | 89.67% |
| Permuted rho=0.1 | 86.5% | 93.0% | 98.0% | 87.33% |
| Iid amplitude ×1.075 | 92.0% | 95.0% | 97.0% | 89.67% |

Normalized curve area is trapezoidal integration over the four recorded evaluation points, divided by 1.62M. It is an approximate average success over learning, not another measured final success rate. Curves between evaluations were not observed.

Correlation and the amplitude control have **exactly equal area for these recorded points**. Their curves cross: the amplitude control leads by 2 percentage points at 0.54M; correlation leads by 1.5 points at 1.08M and 1 point at 1.62M. Both improve the observed area over unit iid by 1.67 points. Thus the present aggregate learning evidence does not require temporal correlation to explain the gain. Correlation beats the permutation by 2.33 area points in this seed, but the amplitude control does too, and conditional KL differs.

The original baseline already reaches 98% at 1.62M. Its 98.5% final held-out result was measured after 8.1M interactions, whereas the pilots stopped at 1.62M. Comparing those endpoints alone would obscure the baseline's rapid early learning. Its iteration-30 checkpoint was not saved; only iterations 0, 100, and 150 are available. The matched-budget baseline evidence is therefore its original evaluation log, not a new held-out evaluation of that checkpoint.

### Identical success does not mean identical policies

On the final 200-episode evaluation:

| Arm | Success count | Mean episode return |
| --- | ---: | ---: |
| Iid | 192 / 200 | 167.295 |
| Correlated | 197 / 200 | 173.325 |
| Permuted | 196 / 200 | 173.490 |
| Scaled iid | 197 / 200 | 170.430 |
| Full baseline, larger training budget | 197 / 200 | 205.390 |

98.5% is simply 197/200; this evaluation has 0.5-percentage-point resolution. The Wilson 95% interval for 197/200 is approximately 95.68–99.49%, describing episode sampling for a fixed policy, not training-seed variability. The aggregate evaluation files do not preserve episode identities, individual returns, or failure trajectories. They cannot tell us whether the same three episodes failed, and they do not support a paired significance test or a return-difference confidence interval.

The method is not a no-op. All 12 actor tensors differ between correlated and scaled iid. Their actor-parameter L2 distance is 3.933. On 64 fixed BC-visited observations with four identical sampling-noise draws per state, their common-evaluation-sampler action RMS difference is 0.0561 in normalized action coordinates. Correlation also differs from the full baseline in all 12 actor tensors and in sampled actions. These are functional differences, not evidence that one policy is better. Different cumulative returns further show why a single binary success count is incomplete; detailed timing and stability of success would require per-episode traces.

Evaluation deliberately uses the same original low-noise sampler for every trained arm. The covariance change occurs during training. This protocol asks whether correlated exploration produces a better learned policy under common evaluation, rather than rewarding one arm for using a different deployment sampler.

### PPO KL diagnostics

These are exact fixed-covariance Gaussian transition KL measurements, averaged over sampled minibatches during optimization on each arm's own rollout states. They are neither the marginal action KL nor the final-update KL. The critic-only warmup iteration is excluded. All arms executed 26 actor-update iterations with 200 loss calls per iteration.

| Arm | Mean conditional KL | Median of iteration means | Largest iteration mean | Mean clip fraction |
| --- | ---: | ---: | ---: | ---: |
| Iid | 0.00963 | 0.01005 | 0.01081 | 40.70% |
| Correlated | 0.01289 | 0.00991 | 0.03658 | 40.51% |
| Permuted | 0.01019 | 0.00988 | 0.01595 | 40.81% |
| Scaled iid | 0.01075 | 0.00920 | 0.03817 | 39.62% |

Correlation's mean KL is 19.9% above scaled iid, but its median is only 7.6% above it and slightly below unit iid's median. Intermittent spikes, especially at iterations 8, 22, and 25, drive much of the mean difference. Scaled iid also has spikes and a slightly larger maximum iteration mean; this does **not** establish that correlation is uniquely unstable. Clip fractions remain close despite different KL behavior. Parameter distance from BC is also similar at the end: 3.262 for correlation and 3.417 for scaled iid.

Later denoising stages account for much more conditional drift than earlier ones. For correlation, the stage means rise from about 0.0021 nats at the first trainable stage to 0.0334 at the final stage. This is consistent with stage-dependent update behavior; it does not by itself identify which stages cause better or worse exploration.

The logged tempered approximate KL uses DPPO's coordinate-averaged log ratio, while the exact diagnostic uses the joint Gaussian density. Their absolute magnitudes are not interchangeable. The original baseline was not instrumented for exact conditional KL, so its usual approximate-KL logs cannot supply a comparable retrospective measurement.

## Part 2: What the evidence supports and what is missing

**No demonstrated temporal-correlation advantage.** One training seed, four curve evaluations, and near-ceiling final scores are insufficient to establish a small method improvement. Equal curve area and success count with calibrated iid make noise strength an adequate explanation of the current aggregate advantage. This is a failure to establish an extra benefit, not proof that the methods are equivalent in every setting.

**Can's ceiling is a real limitation for final success.** All methods reach 97–98% on the training-loop evaluation by 1.62M, leaving little room at that endpoint. Early learning and cumulative return retain some signal. The paper independently reports that exploration-noise-floor changes had little effect on Can, while Square was sensitive to insufficient exploration. This makes task sensitivity a substantive reason to test Square. [DPPO Appendix C.2](https://arxiv.org/html/2409.00588v3)

**Physical dispersion matching is local.** The calibrated iid control was 3.2% above correlated noise in fresh-start frozen EEF variance, substantially closer than unit iid at 15.5% below. That does not ensure matched exploration after the networks learn, or equal coverage of useful contact/recovery states. The existing calibration used the BC checkpoint, not each learned checkpoint.

**Covariance also changes optimization geometry.** Correlation changes both rollout behavior and how Gaussian likelihoods weight errors. The observed KL spikes leave an optimization explanation open. Measurements on different visited states and covariances do not prove that larger KL caused the learning differences. A common-state comparison and end-of-update diagnostics are fixable improvements; a broad causal claim would be premature.

**There is still an informative mechanism result.** Equal injected coordinate variance did not preserve physical exploration strength. Stronger correlation increased physical spread and severely damaged frozen success; a modest independent amplitude increase matched weak correlation's physical spread and observed learning area. Together these results motivate treating temporal structure, perturbation strength, and update geometry as separate experimental factors. That is a useful course-project analysis even without a better-performing algorithm. It is not a new general claim that colored noise never helps.

## Part 3: Recommended experiments, in priority order

1. **Audit existing intermediate checkpoints before more Can training.** Re-evaluate iterations 10, 20, and 30 of the four controlled arms on 500 fresh, explicitly paired reset seeds per checkpoint. Save per-episode success, return, first successful chunk, subsequent loss of success, and episode identifiers. Add action roughness across chunk boundaries and conditional EEF dispersion on a small repeated-start subset. This checks whether equal binary success hides different completion/recovery behavior and whether physical matching survives adaptation. It reduces uncertainty about these specific policies; it does not replace independent training seeds. Original baseline iteration 30 is unavailable, so do not fabricate a matched checkpoint evaluation.

2. **Make Square the next mechanism-screening task.** First evaluate the released Square BC checkpoint and run a short reference pilot to check headroom and runtime. Retain rho=0.1 and the same permutation; recalibrate the iid amplitude on Square instead of reusing 1.075 by assumption. A four-arm, 31-iteration screening comparison gives 2.16M training interactions per arm under the released 50-env, 400-decision configuration. Preserve its original 201-iteration scheduler cycle. Record intermediate checkpoints and richer episode metrics from the outset. The current generic launcher supports Square, but the controlled campaign/calibration wrappers need a small task-generalization change. This is a proposal, not a submitted job.

   The motivation is to test the tradeoff between coherent perturbations and corrective control in a setting where exploration matters more. Correlation may help or may hurt; either outcome is informative. Greater nominal task difficulty does not guarantee useful headroom, so the BC/reference pilot is a gate.

3. **Replicate the informative comparison, then test update geometry if needed.** Add training seeds 1 and 2 for correlated versus calibrated iid on the task with useful headroom. Include the permutation at those seeds if making a claim about natural temporal ordering. Compare a fixed-budget success-curve area and predefined behavioral metrics, and report individual seed curves. If a correlation advantage persists alongside different KL, run a small KL-calibrated optimizer ablation. Before that ablation, record end-of-update conditional KL and its tail quantiles on a fixed evaluation bank, alongside a shared-state action-change diagnostic. Do not tune the learning rate merely from a ratio of the present spike-sensitive averages.

Longer full Can runs and a broad rho sweep have lower priority. If the task/seed follow-up still gives no temporal advantage, conclude that no extra benefit was detected under the tested conditions and retain the well-supported strength/geometry analysis. The PPO ratio-normalization fallback remains available; lack of a positive learning result alone does not require changing projects.

## Reproducible artifacts

- `scripts/analyze_controlled.py`: validates shared controlled-run configurations and evaluation protocol, calculates curve/KL summaries, and draws the figure.
- `scripts/compare_pilot_policies.py`: checks saved actor weights and actions under common observations/noise.
- `checks/results/controlled-analysis/analysis.json`: numerical summaries and limitations.
- `checks/results/controlled-analysis/update-series.json`: the observed optimization diagnostics.
- `checks/results/controlled-analysis/policy-differences.json`: checkpoint hashes and functional differences.
- `checks/results/controlled-analysis/learning-and-kl.png` and `.pdf`: matched-budget curves and KL plots.

No new simulator or training experiments were launched for this analysis. The additional computations were local analysis of completed runs and saved policies.
