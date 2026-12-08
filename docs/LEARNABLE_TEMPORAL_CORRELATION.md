# Does learning temporal noise correlation at each denoising step improve DPPO?

Final course-project report | December 8, 2026

## Research question and answer

At the same interaction budget, does a diffusion policy learn faster when PPO can tune the temporal correlation of its exploration noise at each reverse step? On Robomimic Square, the per-step policy reached **77.60%** final success across three seeds, close to **77.67%** with a fixed correlation of 0.1. The fixed policy also had the highest mean learning-curve area. Per-step learning did outperform a single learned coefficient in final success in all three seeds.

![Reverse diffusion, temporal correlation within an action chunk, and matching sampling and scoring paths](../checks/results/learned-rho-square/figures/method.png)

Figure 1. The diffusion index t counts down to the final transition at zero. The action index h advances through four commands that the robot executes. Each of the seven action coordinates receives its own temporal noise sequence.

## Policy modification

We extend the released DDPM fine-tuning setup of Ren et al. At step t, the correlation between noise samples at action positions i and j is ρₜ raised to the power |i − j|. Each reverse step and action chunk gets a fresh noise draw. The initial latent is independent Gaussian noise. [DPPO paper](https://arxiv.org/abs/2409.00588)

For learned coefficients, ρₜ = 0.95 tanh(uₜ), with uₜ initialized to zero. The actor optimizer updates these coefficients and the denoiser together. PPO scores each stored transition under the old and new Gaussian laws and retains DPPO’s division of the joint log-ratio by 28 (four actions × seven coordinates).

<!-- pagebreak -->

## Experimental design and validation

**Four policies share one sampler and one PPO loss.** Only the rule assigning correlation to the final ten DDPM transitions varies. The independent control uses the same unclipped Gaussian innovations and likelihood code as the other three arms. Marginal noise variance and the fine-tuning schedule are common across arms.

![Four assignments of temporal correlation to the fine-tuned reverse steps](../checks/results/learned-rho-square/figures/experiment-design.png)

Figure 2. Each column is a reverse step. The shared policy fits one coefficient across all ten columns. The per-step policy fits ten.

| Protocol | Setting shared by all four arms |
| --- | --- |
| Start and budget | Released Square behavior-cloning checkpoint state_8000, state observations and MLP actor. Each training seed (0, 1, 2) gets 2.16M primitive interactions. |
| Rollouts and updates | 50 environments × 400 decisions × 4 actions × 27 training iterations. The original 201-iteration learning-rate schedule is retained over this prefix. |
| Primary endpoint | Normalized success AUC. Integrate the four training-stream evaluation rates at 0, 0.72M, 1.44M and 2.16M steps by trapezoids, then divide by the budget. |
| Final policy audit | Checkpoint 30, upstream low-noise sampler, 500 matched episodes per policy. Reset seeds 600000–600499 and the sampling draws are paired across runs. |

**Implementation checks.** CPU tests on Can and Square compared sampling and log densities against a dense Gaussian reference and checked gradients, the normalized PPO ratio, conditional KL and checkpoint reload. Can supplied a simulator smoke test. All 12 Square GPU runs passed checkpoint and final evaluation checks.

<!-- pagebreak -->

## Learning results

**Fixed correlation led on the primary endpoint.** Its average normalized AUC was 58.44%, followed by 57.64% for per-step learning. Final success favored per-step learning over shared learning by 2.2, 6.6 and 7.0 percentage points in seeds 0, 1 and 2.

![Training success by interaction budget and individual-seed final success by method](../checks/results/learned-rho-square/figures/performance.png)

Figure 3. Panel A averages three seeds at four training-stream evaluations (200 episodes per seed and evaluation). Panel B shows each seed’s final audit on 500 paired episodes. The dashed line and the first table row give the previously measured original DPPO baseline. [Team baseline report](https://github.com/yluo5820/DRL-dppo-extension/blob/1adbadb/docs/FINAL_REPORT.md)

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean success | Mean AUC | Mean return |
| --- | --- | --- | --- | --- | --- | --- |
| Original DPPO (ref.) | 75.6% | 74.0% | 74.4% | 74.67% | 56.50% | 153.88 |
| Independent | 71.4% | 76.2% | 76.6% | 74.73% | 56.64% | 152.96 |
| Fixed 0.1 | 75.4% | 78.6% | 79.0% | 77.67% | 58.44% | 160.46 |
| Learned shared | 77.8% | 71.8% | 67.4% | 72.33% | 55.17% | 148.77 |
| Learned per step | 80.0% | 78.4% | 74.4% | 77.60% | 57.64% | 161.94 |

**Interpretation.** Per-step learning had the highest mean final return and the highest final success in seed 0. Its final success fell below the fixed arm in seeds 1 and 2. The 0.07-point difference between their three-seed means gives little basis for choosing between them on final success.

<!-- pagebreak -->

## What did the ten coefficients learn?

The final transition stood out in every seed. Its learned correlation was negative and had the largest absolute value among the ten final coefficients. A shared coefficient ended much closer to zero in all three runs (absolute value below 0.002).

![Learned correlation heatmaps for three seeds with a common diverging scale and final-step traces](../checks/results/learned-rho-square/figures/learned-rho.png)

Figure 4. Each heatmap shows all 31 logged iterations for one per-step run. The trace below isolates t = 0, the reverse transition closest to action execution. Negative correlation means adjacent innovations in the same coordinate tend to offset each other slightly.

## Conclusions and limits

Learning ten coefficients improved final success over learning one. A fixed correlation of 0.1 still had the highest mean AUC and mean final success. The 500 paired episodes help compare the trained policies, while three training seeds on one task limit what we can conclude about learning.

The common evaluation sampler measures what training left in the policy. To test whether the final-step correlation helped learning, retrain with ρ₀ fixed at zero while the other nine coefficients remain learnable, then repeat the same paired audit.

## Evidence and reproducibility

The companion [run data](../checks/results/learned-rho-square/results.json) include the learning curves, final audit results, correlation histories and checkpoint hashes for all 12 runs. Rebuild the figures and PDF from the repository root with `python scripts/render_learned_rho_report.py`. [Pinned DPPO implementation](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648)
