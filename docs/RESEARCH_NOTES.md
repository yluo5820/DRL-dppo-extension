# DPPO research notes and earlier experiments

Initial review date: December 1, 2026. This is the historical research record, including the original proposal and subsequent frozen-policy findings. **For the overall plan, findings so far, next experiments, and potential future directions, start with [the research plan](RESEARCH_PLAN.md).** Earlier proposed gates, candidate rho values, compute matrices, and status statements below describe the sequence of decisions, not additional required work.

**December 3 update:** The full Can run and four controlled pilots are complete. Correlated and calibrated independent noise tie on the observed normalized learning-curve area; one seed does not establish a temporal-correlation benefit. The follow-up Can audits and five-arm Square study are submitted under [the current protocol](SQUARE_AND_AUDIT_PROTOCOL.md). Square performance and calibration quality are observations, not performance gates. See [the learning/KL analysis](CAN_PILOT_ANALYSIS.md) for the completed evidence.

## Decision

Reuse the [official DPPO implementation](https://github.com/irom-princeton/dppo), pinned by `UPSTREAM.json`, and first reproduce fine-tuning from a released behavior-cloning checkpoint. The repository is MIT licensed and includes task configurations and download mappings. Keep its license and attribution. The public revision is not necessarily the exact revision behind every paper figure.

The recommended extension asks: **Does aligning diffusion exploration with physical time improve PPO fine-tuning, or does the pretrained denoiser already provide the relevant structure?** The proposed intervention is covariance across action positions inside a chunk. Treat this as a mechanism study with known prior art, not a claim to have invented colored diffusion noise.

### Frozen-policy pilot decision rules

The first executed pilot keeps the published Can BC checkpoint fixed. It compares the released evaluation sampler, the released stochastic sampler, unclipped iid Gaussian noise, rho=0.5 temporal correlation, its spectrum-matched permutation, and rho=0.8 as a stress test. All correlated noise is within one four-action chunk; there is no cross-decision noise coupling and no change to the initial iid latent.

Use three levels of evidence: conditional action statistics on a shared BC observation bank; repeated 40-step branches from identical reset seeds to measure within-start-state physical diversity; and 100 paired full episodes per arm to measure success. Individual denoising-stage replacement probes measure causal influence under a common-noise coupling. Their squared-change ratios are not an additive decomposition of total action variance, and gain one at the final stage is an expected sanity check.

Before inspecting pilot results, the default fine-tuning candidate is **rho=0.5**, with iid and shuffled-rho=0.5 controls retained. Rho=0.8 is not promoted merely because it has the highest pilot success: its purpose is to reveal sensitivity or failure at stronger correlation. Frozen success alone cannot establish which exploration distribution will learn best; some initial loss may buy useful coverage. Prioritize explaining whether covariance survives denoising, changes physical diversity, and changes task behavior. Mark small or uncertain paired effects as inconclusive. If the intervention changes action statistics but not physical exploration, that is evidence against its proposed mechanism in this setting, not proof that all correlated diffusion exploration is ineffective. The PPO ratio-normalization fallback remains available if this route provides too little informative signal.

### First frozen-policy results

CPU diagnostic job `7473772` completed successfully in 15m16s including setup. Raw results, config, checkpoint hash, and figure are under `checks/results/cluster/log/frozen-cpu-v8`. Every arm used the same 100 initial reset seeds; the initial observation hashes match. There is one frozen BC checkpoint and no RL adaptation in these results.

| Sampler | Success, 100 episodes | Conditional action variance trace | Conditional end-effector variance after 40 steps (mm²) |
| --- | ---: | ---: | ---: |
| BC evaluation | 74% | — | — |
| Released exploration | 58% | 1.1515 | 2,109 |
| Unclipped iid | 55% | 1.1598 | 2,174 |
| Correlated rho=0.5 | 17% | 1.7523 | 5,054 |
| Shuffled rho=0.5 | 23% | 1.7513 | 4,438 |
| Correlated rho=0.8 | 13% | 2.2834 | 8,058 |

The moderate correlated arm loses 38 percentage points to iid (paired episode bootstrap 95% interval: -49 to -26). Its end-effector variance increases by 2,880 mm² (paired reset-state bootstrap interval: 1,317 to 4,698), about 2.3 times the iid total. Equal injected marginal variance therefore did **not** yield equal final-action or physical variance. More physical diversity did not preserve frozen task performance in this setting; whether RL can use it remains untested.

Natural ordering versus shuffled ordering is inconclusive: success difference -6 percentage points (interval -15 to +2), and end-effector variance difference +615 mm² (interval -182 to +1,802). The shared degradation is consistent with a broader change in sampling geometry rather than evidence for a benefit specific to natural time ordering. This does not establish a unique cause: action variance, sample means, contact sensitivity, and the pretrained denoiser's noise assumptions can interact.

Conditional adjacent-action correlation rises from 0.465 (iid) to 0.816 (rho=0.5), but across-chunk action squared differences rise from 0.118 to 0.163. Within-chunk smoothness must not be equated with smoothness over the entire interaction. The stage-replacement influence measurements show stronger attenuation for early injected perturbations; their gains are not retained-entropy fractions. Gain one at the last stage is analytically expected.

A simple control-level calculation explains a substantial confound. For four action positions, the variance of the **sum** of injected noise is proportional to `1ᵀ C 1`, even when `trace(C)=4` is held fixed. Relative to iid, its multiplier is 2.0625 for rho=0.5 and 3.096 for rho=0.8. Any permutation preserves this sum variance. In the actual conditional samples, the variance trace of the summed translation commands rises 2.118 times for rho=0.5, 2.145 times for its permutation, and 3.265 times for rho=0.8. These ratios are consistent with stronger net control perturbations, though nonlinear denoising and robot dynamics prevent treating the simple calculation as an exact model of physical motion. A subsequent variance-matched control should match net chunk perturbation or measured physical spread, rather than assuming equal per-coordinate injected variance already does so.

The observed loss is large enough to justify an **exploratory follow-up**, not an immediate large fine-tuning sweep. Job `7474064` uses fresh reset seeds (40000 onward) and sampling seeds (50000 onward) to compare BC, iid, all-stage rho=0.5, all-stage rho=0.1, and rho=0.5 restricted to the last ten stages, with a late-stage shuffled control. The latter restriction aligns changed noise kernels with the stages DPPO actually optimizes, leaving early frozen stages' noise unchanged. This is a post-pilot hypothesis; compare it within the fresh matched batch rather than selecting the best number across batches. No correlated-policy fine-tuning has been launched.

### Follow-up outcome and next fine-tuning candidate

Job `7474064` completed in 15m29s. Results and figures are under `checks/results/cluster/log/frozen-followup-v9`. The matched fresh-seed cohort gives:

| Sampler | Success / 100 episodes | Physical variance relative to iid |
| --- | ---: | ---: |
| BC evaluation | 71 | — |
| Iid exploration | 52 | 1.00 |
| All-stage rho=0.5 | 33 | 2.09 |
| All-stage rho=0.1 | 45 | 1.11 |
| Last-ten-stage rho=0.5 | 25 | 1.55 |
| Last-ten-stage shuffled rho=0.5 | 35 | 1.65 |

Rho=0.1 is the **most reasonable first small fine-tuning candidate among those tested**, with matched iid and a rho=0.1 permutation control needed for the subsequent RL study. It raises conditional end-effector variance by 404 mm² (paired start-state bootstrap interval 252–589), while its success difference is -7 percentage points (paired episode interval -15 to +1). This is evidence of a modest exploration change, **not** evidence of improved performance or established noninferiority. The data still permit a meaningful initial success cost.

Restricting rho=0.5 to the last ten stages did not rescue frozen performance: -27 percentage points versus iid (interval -37 to -17). It reduced physical variance relative to all-stage rho=0.5, yet its observed success remained low. The changed stages are aligned with the trainable DPPO stages, but this alone does not guarantee useful exploration. “Unchanged early noise” here is relative to the matched unclipped iid control; the original released sampler still has its distinct clipping convention.

The GPU repeat also passed, with iid at 57%, rho=0.5 at 29%, shuffled rho=0.5 at 31%, and rho=0.8 at 12%. The loss from moderate all-stage correlation appears in all three batches, while its size varies substantially. Report batch-specific paired effects; do not pool repeated reset seeds or treat repeated evaluation of one checkpoint as independent training seeds. These are exploratory, unadjusted intervals across several comparisons. We have no evidence yet that correlation improves RL learning.

Before interpreting any RL gain as a temporal-order benefit, retain the shuffled control and consider matching net chunk perturbation variance. The natural-order arm has not shown an advantage over shuffling in these frozen experiments. The ratio-normalization fallback remains documented; the correlated-noise mechanism study already has informative negative results, so a switch is not required merely because the first intervention hurt success.

## What we are reproducing

DPPO embeds denoising in an environment MDP. Conditional transitions are Gaussian, so policy gradients can use denoising-transition likelihoods without computing the marginal likelihood of the final action. Rewards arrive through environment interaction. Practical ingredients include an environment-state critic, denoising discounting, selective fine-tuning of late stages, and noise floors. Its evidence supports structured exploration and robust fine-tuning in the tested settings, not a universal superiority theorem. Its appendix already compares injecting noise throughout denoising with injecting it only at the final stage. [DPPO, Sections 4, 6, and Appendix C](https://arxiv.org/html/2409.00588v3)

There are three distinct reproduction claims:

1. **Plumbing:** model sampling, likelihoods, optimization, simulator integration, evaluation, and checkpoint loading work.
2. **Checkpoint-start reproduction:** run the released fine-tuning configurations from the released BC checkpoints and compare learning curves.
3. **End-to-end reproduction:** reproduce BC pretraining as well, then fine-tune those policies. This adds a separate source of variation and requires reconciling checkpoint provenance and pretraining settings.

Start with (2) after (1). Do not describe it as end-to-end reproduction. No RL training has run during initial setup.

## Relevant literature and overlap

This is a targeted primary-source review, not an exhaustive systematic review. Dates below are first arXiv submission dates where applicable. Image-reward optimization and online robot control are different settings.

| Work | Relevant idea | Consequence for this project |
| --- | --- | --- |
| [Colored Noise in PPO](https://arxiv.org/abs/2312.11091), 2023 / AAAI 2024 | Correlated action sampling for ordinary PPO | The RL motivation has precedent; do not claim temporal correlation in PPO is new. |
| [ReinFlow](https://arxiv.org/abs/2505.22094), May 2025 | Adds learnable stochasticity to flow transitions for tractable likelihoods and exploration | This has substantive RL motivation. A blanket dismissal of flow follow-ups as mere model substitution would be inaccurate. |
| [DSRL](https://arxiv.org/abs/2506.15799), June 2025 | RL selects initial noise while a diffusion policy remains frozen | Broad latent-noise steering is already occupied. |
| [Flow Matching Policy Gradients / FPO](https://arxiv.org/abs/2507.21053), July 2025 | PPO-like optimization using conditional flow-matching losses | Useful comparison for optimization of generative policies; changing model family alone is not our question. |
| [D²PPO](https://arxiv.org/abs/2508.02644), August 2025 | Dispersive representation regularization | An existing DPPO extension, relatively orthogonal to action-time covariance. |
| [D3P](https://arxiv.org/abs/2508.06804), August 2025 | State-aware allocation of denoising computation through RL | Adaptive effort for critical control decisions is well motivated but already directly explored. |
| [AdaEnt](https://openaccess.thecvf.com/content/ICCV2025/papers/Yan_Entropy-Adaptive_Diffusion_Policy_Optimization_with_Dynamic_Step_Alignment_ICCV_2025_paper.pdf), ICCV 2025 | Adaptive entropy and denoising-step alignment for image generation | Generic learnable variance and stage schedules need a more specific contribution. |
| [TruDi](https://arxiv.org/abs/2606.15260), June 2026 | KL constraints over full diffusion trajectories in on-policy control | A generic trajectory-level trust-region proposal has direct overlap. |
| [Kolmogorov Regression for Robust Diffusion Policies](https://arxiv.org/abs/2606.18186), June 2026 | Colored covariance and precision-weighted diffusion training | Colored robot diffusion is prior art; our proposed focus is controlled online PPO fine-tuning. |

Additional overlap: the [AAAI 2025 doctoral abstract “Diffusion Models for Robotics”](https://ojs.aaai.org/index.php/AAAI/article/view/35334) explicitly proposes colored Gaussian noise for robot trajectories; [What Matters for Batch Online RL in Robotics?](https://arxiv.org/abs/2505.08078) uses temporally correlated rollout noise. Neither should be omitted from a final related-work discussion. [Colored Noise Diffusion Sampling](https://arxiv.org/abs/2605.30332) studies frequency-dependent sampling for images; [Flow-DPPO](https://arxiv.org/abs/2606.11025) studies divergence control for image/video rewards. These provide adjacent mechanisms, not direct evidence that our robot-control hypothesis holds.

The search did not establish an exact prior study with all the proposed DPPO controls. This is not a novelty guarantee.

### Follow-up audit and course fit (December 1, 2026)

The closer review strengthens the prior-art qualification. [Kolmogorov Regression, Section 2 and Algorithm 1](https://arxiv.org/html/2606.18186v1) explicitly uses a fixed Matérn covariance in both forward and reverse robot-trajectory diffusion, changes the denoising loss, and reports PushT experiments. This is implemented prior work as described by its authors, not merely the earlier doctoral-abstract proposal. Its reported results have not been independently reproduced here. The proposed project must not claim to introduce correlated noise into robot diffusion.

[MCDC (November 2026)](https://arxiv.org/abs/2611.15585) couples initial noise between neighboring planning chunks while retaining each chunk's standard-Gaussian marginal, with no retraining. This is distinct from our within-chunk reverse-transition covariance and online PPO updates, but reinforces that control-motivated correlated diffusion randomness is established.

The narrower course contribution remains a controlled question about **noise entropy, temporal structure, and useful environment exploration during DPPO fine-tuning**. It combines existing ingredients; its value should come from discriminating explanations rather than naming a new algorithm. The supplied syllabus connects this to L6 (maximum entropy), L8 (exploration), L9 (temporal abstraction), L12 (generative policies), and L5 (likelihood ratios and trust regions).

Match injected-noise entropy carefully: the time-permuted covariance preserves its eigenvalues and determinant, but that does not guarantee equal entropy of final actions after a nonlinear denoiser. Frozen-policy probes separate immediate sampling effects from learning effects. During RL, covariance also changes likelihood geometry, so equal observed KL is an additional diagnostic rather than proof that all optimization effects have been removed.

The best small alternative suggested by the syllabus is **an analysis of PPO ratio normalization**, connecting L5 and L16's discussion of token/sequence normalization. Ignoring coordinate-wise log-probability clamps, averaging D coordinate log-ratios gives R_mean = R_joint^(1/D). Thus identical numerical PPO clipping settings need not correspond to the same joint-ratio clipping thresholds or initial gradient scale. Compare sum and mean reductions, then calibrate clipping, initial gradient scale, and measured conditional KL. Start at a fixed checkpoint and action horizon; changing horizon also changes control and possibly pretraining, so it is a separate experiment. This is an optimization analysis, not an unclaimed new diffusion algorithm or a presumption that the original heuristic is wrong.

Another natural syllabus direction, denoising credit assignment (L2/L3/L9/L18), has direct overlap. DPPO Appendix C.2 already evaluates a denoising-state value estimator, and [DIA (September 2026)](https://arxiv.org/abs/2609.12245) learns intermediate denoising advantages and combines them with the environment PPO advantage. A generic denoising-aware critic is therefore not recommended as our extension. Shared-state rollout groups could study critic-free variance reduction (L16), but simulator branching and equal-interaction accounting add enough complexity that this is a lower-priority option.

Updated recommendation: retain the covariance mechanism study as the leading diffusion-side project, use ratio-normalization analysis as the simplest fallback, and do not implement multiple modifications simultaneously. First verify that injected temporal correlation measurably changes final-action and environment exploration under the frozen checkpoint.

## Proposed extension: temporal covariance within an action chunk

Let the chunk contain H actions, each of dimension d. Change a stochastic denoising transition to

\[
a^{k-1}=\mu_\theta(s,a^k,k)+\sigma_k(L_\rho\otimes I_d)z,
\quad z\sim\mathcal N(0,I),\quad L_\rho L_\rho^\top=C_\rho,
\]

\[
(C_\rho)_{ij}=\rho^{|i-j|},\qquad 0\leq\rho<1.
\]

This is an AR(1)-style covariance over **physical action time**, not correlation across successive denoising stages or across environment decisions. Resample independent z at each transition and each policy call. Start with fixed rho, leaving the network architecture and initial latent prior unchanged. Use the same covariance convention in all stochastic reverse transitions; the early mean network can remain frozen as in upstream. Report this choice explicitly because even a frozen network's transition distribution changes.

The covariance has unit diagonal and is positive definite for the proposed range. Thus each coordinate's injected variance and total injected energy match the iid case. Coherent perturbations could produce sustained pushes or motion changes that affect the world, whereas alternating perturbations may cancel. This is an RL-specific motivation: exploration should induce useful state transitions and reward discovery. It is not a claim that the original denoiser produces independent actions; that network can already learn strong correlations.

The hypothesis can fail naturally. Correlation can suppress quick corrections, amplify open-loop displacement, impair contact transitions, or be erased by the denoiser. A changed sampler can also be mismatched to BC training. Keeping the mean network does not preserve the original diffusion model's sampling distribution, although the modified full-rank Gaussian chain still defines a valid stochastic policy.

### Likelihood and optimization details that must be handled

The local official implementation in `model/diffusion/diffusion_vpg.py` clips Gaussian noise and uses separate sampling and log-probability standard-deviation floors. `model/diffusion/diffusion_ppo.py` clips coordinate log-probabilities, restricts to the reward horizon, then averages over action/time coordinates before exponentiating a difference. This is a stabilized surrogate, not the unmodified joint Gaussian PPO ratio. These observations come from the pinned local source, not a claim that the paper's theory is wrong.

Leave the upstream reproduction untouched. For the controlled covariance experiment:

1. Build an independent-noise control with the same likelihood conventions as the correlated variant. Disable stochastic-noise clipping for both; store the actual pre-action-clipping latent transitions. Clipping the predicted denoising mean is compatible with a Gaussian transition. Clipping a sampled transition and then scoring it as an ordinary Gaussian is not.
2. Use a matching covariance and standard deviation in sampling and scoring. For residual r, score using r^T Sigma^{-1} r and log det Sigma, preferably through Cholesky solves. Do not just substitute correlated random numbers while retaining diagonal likelihoods.
3. Choose one ratio reduction for the controlled family. A practical first choice is log r = (log p_new - log p_old)/(H d), preserving the scale of upstream's averaged convention while omitting coordinate-wise clamps. Label this a normalized surrogate. A true joint-ratio experiment is separate and needs its own clipping calibration.
4. Use H = executed chunk length = 4 initially, as in the selected MLP configurations. Avoid dropping correlated coordinates from a joint density. Even a discarded tail can affect the executed prefix through later denoising.
5. Keep rho fixed during each rollout and PPO update. Test rho=0 against the iid control numerically. Test covariance sampling, log-density, gradients, and save/load parity before training the variant.

Changing covariance changes both exploration and the likelihood/optimization geometry. A fixed-covariance conditional KL is 0.5 (mu_old - mu_new)^T Sigma^{-1} (mu_old - mu_new). Record this per stage, and compare learning under similar observed policy drift before attributing all gains to exploration.

### Controls that distinguish explanations

| Arm | What it establishes |
| --- | --- |
| A. Unmodified released DPPO | The reproduction reference |
| B. Matched iid Gaussian control | The effect of removing sampling/scoring heuristics |
| C. Time-aligned covariance | The combined effect of temporal covariance on exploration and optimization |
| D. Permuted covariance P C P^T | Same eigenvalues, trace, determinant, marginal variances, and entropy, but different alignment with physical time |

For H=4, use a fixed nontrivial permutation such as [0,2,1,3]; reversal would preserve this AR(1) covariance and is not a useful control. Pre-register one moderate rho (e.g. 0.5), with rho=0.8 as a small pilot sensitivity check. Do not tune separately on each test seed.

Equal trace is not equal entropy: correlation lowers log determinant. Equal coordinate variance is also not equal physical displacement: variance of the sum of actions rises with positive correlation. The permuted control addresses covariance-spectrum confounding; additional iid amplitude or displacement-matched diagnostics help assess scale. Neither alone identifies every mechanism. An external action-smoothing control is optional; it answers a different intervention question and should not replace the covariance-aware controls.

## Baseline and experiment protocol

Use **Can with state observations and an MLP policy** for the initial core project. Square is an optional second task with contact-sensitive precision; promote it if Can has insufficient headroom or the first study is complete. Hopper is an optional simulator/debugging task. Start without pixel rendering, Transport, Furniture-Bench, or Kitchen to limit dependencies and compute. The course does not require a broad benchmark campaign; prioritize a reliable result and explanatory controls.

Pinned configuration facts:

| Task | Environments | Rollout decisions/environment | Executed actions/decision | Primitive steps per training rollout | Iterations including evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hopper | 40 | 500 | 4 | 80,000 | 1,000 |
| Can | 50 | 300 | 4 | 60,000 | 151 |
| Square | 50 | 400 | 4 | 80,000 | 201 |

Both manipulation configurations use 20 denoising stages and fine-tune the last 10. Evaluation iterations occur every 10 iterations, including iteration 0, rather than collecting training data. Under the unmodified loop, Can has 135 training rollouts (~8.1M primitive steps) and Square has 180 (~14.4M). Log actual primitive steps separately from policy calls, denoising transitions, and evaluation interactions. The training counter increments nominal chunk length even if an episode terminates inside a chunk; describe that counting convention.

The default Can fine-tuning config selects `state_5000.pt`; its comment distinguishes a `state_8000.pt` checkpoint for a different comparison. Do not silently mix them. Released BC configs also need reconciliation: Can defaults to 3,000 pretraining epochs while the fine-tuning config names a 5,000 checkpoint; Hopper defaults to 200 while naming a 3,000 checkpoint. End-to-end reproduction needs the intended settings, scheduler, data split, and checkpoint selection fixed first.

### Stage 1: reproduction acceptance gates

- Record source SHA, simulator versions, dependency freeze, GPU/driver, CPU allocation, resolved config, seed, checkpoint/data hashes, and all overrides.
- Evaluate the exact starting checkpoint under the matching task config and normalization statistics. Include it as the BC baseline.
- Run a short simulator smoke that reaches actor updates after critic warmup and completes evaluation episodes. A successful synthetic CPU test is not this gate.
- Pilot one seed with full batch semantics. Check finite losses, nonzero actor updates, reward/success logging, and checkpoint reload. Measure wall time and memory.
- Run three seeds for the main baseline; five if affordable. Use identical initial checkpoints and paired training-seed IDs across methods. Common seeds do not guarantee identical trajectories after policies diverge.
- Compare the corresponding paper curve and task setting, rather than selecting a headline number from another architecture or checkpoint. If curves diverge materially, investigate before launching the extension sweep.

Reducing environment count is an implementation change. If necessary, increase rollout length so n_envs * n_steps * act_steps stays comparable, while acknowledging that trajectory diversity and GAE segment length still change. Keep minibatch scale, updates per data point, evaluation conventions, and learning-rate schedules explicit.

### Stage 2: frozen-policy diagnostics

Before RL updates, use the same checkpoint and a fixed observation/reset bank. Compare A–D for output covariance, adjacent-action differences, bound saturation, task success, state displacement, and visited-state coverage. Use common initial latents and underlying white-noise draws for paired conditional sampling when appropriate. Repeat with independent draws to avoid relying on one noise bank.

Log the correlation of perturbations before and after denoising to test whether the denoiser preserves the proposed signal. kNN distance to normalized demonstration states can be a descriptive proxy, but is not a proof of manifold membership or safety. Record stage-specific failures such as grasp loss and insertion failure where environment instrumentation makes them observable.

### Stage 3: controlled fine-tuning

The current first step is the [weak-correlation pilot protocol](CONTROLLED_PILOT.md): four controlled arms (iid, rho=0.1, permuted rho=0.1, calibrated iid amplitude), one seed each, 31 iterations / 1.62M training primitive interactions. The original full DPPO run remains a separate reproduction reference. Calibration uses physical dispersion without selecting on reward, then validates on fresh starts. Only informative comparisons advance to additional training seeds; a broad sweep is not a course-project requirement.

Primary outcomes: success/return at a fixed interaction budget, learning-curve area up to that budget, and wall time. Secondary diagnostics: primitive interactions to threshold, state coverage, action roughness, failures by stage, covariance spectra, conditional KL by denoising stage, clip fraction, gradient norms, and initial sampler damage before training.

Use a prespecified final checkpoint or a separate validation selection rule. Evaluate at least 100 episodes per final trained seed if feasible; keep held-out evaluation seeds separate from training. Plot every training seed, aggregate at the seed level, and report episode-level binomial uncertainty separately. Three seeds yield preliminary evidence and wide uncertainty; do not treat 300 episodes from three policies as 300 independent training runs.

## Failure analysis commitments

| Observation | Plausible explanation | Evidence to collect before claiming it |
| --- | --- | --- |
| Correlation disappears at the action output | The denoiser determines the relevant geometry | Stage-wise noise/output covariance on fixed observations |
| Smoother actions but lower return | Useful corrective modes were suppressed | Coverage, contact/recovery failures, high-frequency action spectrum |
| Larger displacement and more failures | Excessive open-loop commitment | Displacement-matched iid diagnostic and failure rate |
| Correlated and permuted variants both improve | Spectrum, entropy, or optimizer geometry matters more than temporal adjacency | Matched spectra/entropy and per-stage KL |
| Improvement vanishes after drift calibration | Effective update size explains the gain | Measured conditional KL, actor updates, and clip fractions |
| Both B and C fail while A works | Upstream heuristics or changed policy distribution dominate | B vs A learning curves and pre-RL sampler evaluation |
| Initial performance falls but adaptation recovers | BC/sampler mismatch imposes a transient cost | Step-zero evaluations and recovery time |
| Benefits vary sharply across tasks | Temporal coherence trades exploration against correction | Same rho/controls across tasks, task-specific failure labels |

These are hypotheses, not conclusions to assign after observing one noisy curve. Preserve all failed seeds and explain exclusions before seeing outcomes.

## Compute and milestones

Do not promise a runtime before the cluster pilot. As a rough historical reference, the paper reports 42.0 and 65.6 seconds per Can and Square training iteration with 50 CPU threads and an NVIDIA L40. Multiplying by configured iteration counts gives roughly 1.8 and 3.7 hours, respectively; this is arithmetic from the paper's setting, not a benchmark of our scripts, and excludes or approximates evaluation, startup, data transfer, contention, and failed runs. [DPPO Appendix D](https://arxiv.org/html/2409.00588v3#A4)

The 12-run Can matrix is roughly 21 accelerator-hours under those assumptions; the optional 24-run two-task matrix is roughly 65. These are planning arithmetic, not reserved resources or requirements. Replace them using a measured pilot. CPU simulation can dominate, so GPU model alone is insufficient for planning. The user prioritizes a small, thoughtful project rather than heavy results, and cluster setup can reuse their VLM/DLM projects.

Suggested order rather than assumed deadline: environment and checkpoint evaluation; one-seed pilot; multi-seed baseline; frozen-policy diagnostics and implementation checks; controlled sweep; failure analysis and report. Pretraining and extra benchmarks are stretch goals.

## Alternatives kept in reserve

**Execution-aware diffusion:** nearer-term actions will be executed before new feedback arrives, while distant actions are provisional. Per-position noise levels or causal denoising could reflect that asymmetry. [Diffusion Forcing](https://papers.nips.cc/paper_files/paper/2024/hash/2aee1c4159e48407d68fe16ae8e6e49e-Abstract-Conference.html) is relevant machinery. This is a natural control motivation, but changes to pretraining, architecture, and likelihood credit assignment make it a larger course project.

**Denoising trust-budget analysis:** measure how stage-wise policy drift accumulates with chain length. This is valuable analysis, but stage heuristics in DPPO and full-trajectory constraints in TruDi make another generic adaptive trust region less distinctive.

Recommendation: establish the baseline, then test the covariance hypothesis with the matched and permuted controls. Commit to the mechanism and evidence, not to outperforming DPPO.
