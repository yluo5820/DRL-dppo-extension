# Baseline: reproducing released DPPO fine-tuning

**Scope.** We reproduce fine-tuning from the authors' released behavior-cloning (BC) checkpoints on Robomimic Can and Square. The closest paper comparison is Figure 5 and Table A7 of [Ren et al., 2024](https://arxiv.org/abs/2409.00588v3); the paper's policy-parameterization comparison uses different settings. We pin the [official implementation](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648) at `cc7234a`. This tests the released training pipeline and establishes a reference for our modification, without reproducing BC pretraining.

**Setup.** Both tasks use state observations, MLP policies, four predicted/executed actions, 20 DDPM denoising steps with the last ten fine-tuned, and 50 parallel environments. We retain the released optimizer settings: actor/critic learning rates 0.0001/0.001, ten PPO epochs, environment discount 0.999, GAE 0.95, and denoising discount 0.99. Can uses the released state-5000 BC checkpoint specified for the diffusion-RL comparison; Square uses state-8000. Counts below are primitive training interactions and exclude evaluation.

| Completed baseline | Training budget and seeds | Separate final evaluation |
| --- | --- | --- |
| Can | 8.10M; one seed; full 151-iteration released run | 98.5% (197/200 episodes) |
| Square | 2.16M per run; three seeds; 31-iteration prefix | 74.67% mean (500 paired episodes per seed) |

![Local baseline learning curves and approximate published Figure 5 readings](../checks/results/square-screen/baseline-comparison/baseline-comparison.png)

Figure 1. Comparison over matched budget prefixes. Paper points are approximate readings of Figure 5's mean curve, rounded to whole percentages; they are not raw runs. Can is one local seed and Square three. Paper values derive from Ren et al. (CC BY 4.0).

**Agreement with the paper.** At 1.62M interactions, Can's logged training-stream success is 98%, versus approximately 98% in Figure 5. At 2.16M, Square's three-seed logged mean is 72.83%, versus approximately 73%. Intermediate checkpoints also track the published curves descriptively. The figure readings have roughly two percentage points of extraction ambiguity, not a statistical confidence interval; they cannot support an equivalence claim.

**Protocol differences.** The paper reports 50 evaluation episodes, while the released loop produces 200; our separate Square audits use 500. Its 72.83% curve endpoint and 74.67% audit mean therefore refer to different evaluation cohorts. Square stops early while retaining the released 201-iteration learning-rate schedule; full-budget convergence is untested. The full Can endpoint uses more training than the controlled modification study. Can's 1.62M prefix is supported by logs, since that checkpoint was not saved. Exact correspondence between released checkpoints and the paper's individual seeds is unknown.

**Supported claim.** Released-code DPPO fine-tuning learns successfully and closely resembles the overlapping published learning-curve prefixes. This is a partial reproduction: it does not establish replication of pretraining, all methods in the paper, or full-budget multi-seed performance. Additional baseline comparisons can extend this section independently of the correlated-noise study.

Sources: [DPPO Figure 5](https://arxiv.org/html/2409.00588v3#S5.F5), [baseline configuration and provenance audit](BASELINE_COMPARISON.md), [numerical comparison](../checks/results/square-screen/baseline-comparison/comparison.json).
