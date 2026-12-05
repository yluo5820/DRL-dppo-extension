# Paper-to-run baseline comparison

December 5, 2026. Reference: Ren et al., [DPPO, arXiv:2409.00588v3](https://arxiv.org/abs/2409.00588v3), especially Figure 5 and Tables A6/A7; Figure 7, Figure A9, and Table A9 distinguish a different comparison. Local evidence: the actual resolved configurations, source manifests, complete training logs, and evaluations of the unchanged released DPPO baseline.

**Outcome:** we reproduce the released-code fine-tuning behavior and obtain close descriptive agreement with Figure 5 over the overlapping early-learning budgets. This is not an exact replication of the paper's full seed-averaged curves or its whole benchmark. The original task choice was legitimate: Can and Square are both published DPPO benchmarks.

## Which published experiment is the reference?

Figure 5 compares diffusion-RL methods using three Robomimic seeds. Table A7 matches our 1e-4 actor learning rate and Can/Square minibatches of 7,500/10,000. Table A9, for the policy-parameterization comparison, instead lists Square actor LR 1e-5 and DPPO batches 75,000/100,000. Appendix E.6 specifies 50 evaluation episodes. Figure 5 plots Can to 3M interactions and Square to 10M. [Paper, v3](https://arxiv.org/html/2409.00588v3)

The pinned release is [`cc7234a`](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648), dated February 4, 2025. Its [Can configuration](https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/cfg/robomimic/finetune/can/ft_ppo_diffusion_mlp.yaml) explicitly selects `state_5000.pt` for the diffusion-RL comparison and comments that `state_8000.pt` is for the policy-parameterization comparison. Our Can run uses the former. The [Square configuration](https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/cfg/robomimic/finetune/square/ft_ppo_diffusion_mlp.yaml) selects `state_8000.pt`. We use these released weights; we did not retrain behavior cloning or establish that they are the exact files used for every published seed.

The different table values are recorded as printed; we do not assume a typo or an unreported conversion of batch units. In the inspected release, a minibatch indexes flattened environment-decision/denoising-transition pairs. This supports choosing Figure 5 as the nearest reference and prevents claiming that the same runs also reproduce Figure 7/A9 exactly.

## What actually ran

The comparison script verifies unchanged upstream source in all four baseline training manifests and checks the following resolved fields against the pinned configuration. The public [comparison artifact](../checks/results/square-screen/baseline-comparison/comparison.json) records source hashes and checkpoint hashes without copying cluster access details.

| Setting | Can baseline | Square baseline |
| --- | --- | --- |
| Observations / action dimensions | State, 23 / 7 | State, 23 / 7 |
| Predicted and executed chunk | 4 / 4 | 4 / 4 |
| DDPM steps / fine-tuned steps | 20 / 10 | 20 / 10 |
| Released BC checkpoint | `state_5000.pt` | `state_8000.pt` |
| Actor hidden layers | 512, 512, 512 | 1024, 1024, 1024; conditioning MLP |
| Actor / critic learning rate | 1e-4 / 1e-3 | 1e-4 / 1e-3 |
| PPO epochs / minibatch transitions | 10 / 7,500 | 10 / 10,000 |
| Parallel simulators | 50 | 50 |
| Primitive episode horizon | 300 | 400 |
| Chunk decisions per rollout, per worker | 300 | 400 |
| Primitive training steps per rollout | 60,000 | 80,000 |
| Executed iterations / training rollouts | 151 / 135 | 31 / 27 |
| Training interactions | 8.10M | 2.16M per seed |
| Learning-rate scheduler cycle | 151 | 201, retained despite shorter run |
| Training seeds | 0 | 0, 1, 2 |

Both use the released gamma 0.999, GAE lambda 0.95, denoising discount 0.99, noise floors 0.1, and PPO clipping schedule. The full Can baseline retains the released training duration. Square changes the run duration to 31 iterations and saves checkpoints more often; it retains the released optimizer schedule. The release's default Square duration would be 14.4M training interactions under this loop. This study therefore covers an early-learning prefix, not Square's asymptotic performance.

Evaluation iterations collect no training interactions. For Can, 151 iterations include 16 evaluations, leaving 135 training rollouts: `135 x 50 x 300 x 4 = 8.10M`. For Square, 31 iterations include four evaluations: `27 x 50 x 400 x 4 = 2.16M`. Diagnostic and evaluation interactions are separate from these budgets.

## Matched-budget curves

The following paper numbers are **approximate readings of the red DPPO mean curve in Figure 5**, rounded to whole percentages. They are not the authors' raw data. Our values come directly from saved training-loop evaluations; Square averages the three runs equally.

| Task | Training interactions | Paper Figure 5, approximately | Our training-stream success |
| --- | ---: | ---: | ---: |
| Can | 0 | 66% | 67.00% |
| Can | 0.54M | 88% | 86.50% |
| Can | 1.08M | 94% | 92.50% |
| Can | 1.62M | 98% | 98.00% |
| Square | 0 | 43% | 39.17% |
| Square | 0.72M | 51% | 49.83% |
| Square | 1.44M | 66% | 63.67% |
| Square | 2.16M | 73% | 72.83% |

![Matched-budget baseline curves](../checks/results/square-screen/baseline-comparison/baseline-comparison.png)

These prefixes have similar learning trajectories. Initial Square success and some intermediate points are lower locally; the final overlapping points are close. We do not interpret the differences as significant, establish statistical equivalence, or claim improved sample efficiency. Paper curves average three training seeds, whereas Can has only one local seed, and evaluation cohorts differ.

The full Can run ends at 8.10M interactions with 100% on its training-loop evaluation and **197/200 = 98.5%** on the separate seed-10000 evaluation. Its duration extends beyond Figure 5's Can panel. At the controlled pilots' 1.62M budget, the original baseline reaches 98% on its training stream, but its iteration-30 checkpoint was not saved; a new matched-checkpoint audit is unavailable.

Square's separate checkpoint-30 audit scores **75.6%, 74.0%, and 74.4%**, averaging **74.67%** across training seeds. Its training-stream endpoint is **73.5%, 73.0%, and 72.0%**, averaging **72.83%**. These are evaluations on different cohorts, not contradictory results or interchangeable estimates. The final report uses the paired audit cohort for comparisons between modification arms.

## Evaluation and implementation differences

1. **Evaluation sample count.** Our original evaluator runs 50 workers for 300/400 chunk decisions, with four primitive actions per decision. At horizons 300/400, this yields four episodes per worker, or 200 episodes. The separate audits use 500 explicitly paired reset seeds. Neither reproduces the paper's reported 50-episode cohort.
2. **Success definition and stochasticity.** The release calculates `max(chunk reward) / 4 >= 1`, requiring at least one fully successful four-action chunk under binary primitive rewards. Audits preserve this criterion. The paper's prose does not specify this aggregation detail. Evaluation uses the upstream DDPM low-noise mode: an iid initial latent, original reverse noise with a 0.001 floor except a deterministic final step, and clipped innovations. It is not a deterministic policy in the ordinary sense.
3. **Pretraining and exact provenance.** Released checkpoints and normalization files are hash-recorded, but BC pretraining is not reproduced. A later public code commit is not proof of the exact source revision, checkpoint, or seeds behind each paper figure.
4. **Runtime.** Our recorded environment uses Python 3.10.22, PyTorch 2.4.0, NumPy 1.26.4, MuJoCo 2.3.7, Robosuite 1.4.1, and the pinned Robomimic compatibility revision described in [environment notes](../environment/README.md). Exact paper runtime parity is not established. Wall-clock speed is not compared across different hardware and CPU allocations.
5. **Controlled variants.** Unbounded innovations and unclamped coordinate log densities are shared by all four controlled arms, with covariance-matched Gaussian scoring and the retained log-ratio division by 28. They are deliberate deviations from the unchanged original DPPO reference. The correlation claim is primarily evaluated against the controlled iid/stronger-iid arms.

## Reproducing this comparison

Run `python3 scripts/compare_paper_baselines.py` with the recorded local run evidence. To regenerate the paper readings, download the versioned [PDF](https://arxiv.org/pdf/2409.00588v3) to `tmp/pdfs/dppo-2409.00588v3.pdf` and render page 9 with Poppler at a 3,600-pixel longest side to `tmp/pdfs/paper-page9-large.png`. The script checks its dimensions, crops the two panels, samples the red line at the recorded columns, and stores the source PDF/image hashes and coordinate rule. Visual inspection confirmed the sampled line is DPPO. Values near the axes use the nearest interior pixels. Allow roughly two percentage points for reading/curve ambiguity; this is not a confidence interval.

The [panel crop](../checks/results/square-screen/baseline-comparison/paper-figure5-can-square.png) is adapted from Figure 5 of Ren et al., *Diffusion Policy Policy Optimization*, arXiv:2409.00588v3, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: crop and image-based point extraction. No paper uncertainty bands were reconstructed. The pinned checkout contained no original curve arrays in the inspected data-file types; this does not assert that such arrays cannot be obtained elsewhere.

The accurate reproduction claim is: **fine-tuning from released checkpoints with the pinned DPPO implementation, plus approximate agreement with the relevant published learning-curve prefixes.** Full BC reproduction, exact paper-figure replication, full-budget multi-seed Square results, and paper-wide benchmark validation remain outside the completed scope.
