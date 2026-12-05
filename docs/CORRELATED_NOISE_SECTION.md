# Does temporal noise structure improve DPPO exploration?

**Question.** Temporally aligned perturbations could produce purposeful movement instead of cancelling across actions. We test whether correlation within a diffusion policy's action chunk improves learning beyond simply increasing independent noise, and whether natural temporal order matters.

**Controlled design.** We correlate reverse-step Gaussian innovations across four executed action positions with `C[i,j] = 0.1^abs(i-j)`, independently per action coordinate. Noise is fresh at each denoising step and decision; the initial latent stays iid. Five arms compare original DPPO, controlled iid, natural correlation, permutation `[0,2,1,3]` (same covariance spectrum and marginal variances), and stronger iid. On Square, stronger iid uses 1.1x noise amplitude, calibrated to frozen-policy physical dispersion without reward selection. Controlled arms share unclipped Gaussian innovations, covariance-aware likelihoods, and the released log-ratio normalization. Square uses three training seeds and 2.16M interactions per run; all learned policies share one evaluation sampler.

![Square final success and learning-curve area, with individual training seeds](../checks/results/square-screen/baseline-comparison/square-final-results.png)

Figure 1. Final success: 500 paired audit episodes per policy. Curve area: four training-stream evaluations, normalized by budget. Dots show training seeds; bars show means.

**Main result.** Natural correlation and stronger iid achieve 75.73% and 75.67% mean success. Their paired seed differences are +1.4, -5.2, and +4.0 percentage points (pp); learning-curve area favors stronger iid. Permutation leads natural ordering by 1.67 pp on average but loses in one seed. The one-seed Can pilot also showed no gain (both 98.5%); Square retains substantial headroom, so saturation alone cannot explain the result.

**Mechanism tests.** Permutation produces less physical spread in eight of nine learned-policy comparisons. Holding weights and states fixed, swapping natural for permuted noise changes acquisition success by only +0.78/+0.07 pp at branch steps 80/200; paired intervals include zero. The 12,480 continuations cover only 20 reference trajectories, so this tests local sampler utility, not training-time visitation. Covariance also changes Gaussian gradient weighting through its inverse. A 0.05-nat conditional-KL cap on a 256-transition bank reduces both performance and actor work:

| Square method | KL-capped success | Change (pp) | Actor steps retained |
| --- | ---: | ---: | ---: |
| Natural correlation | 66.20% | -9.53 | 38.4% |
| Permuted correlation | 68.20% | -9.20 | 46.5% |

**Contribution and limits.** This controlled study separates temporal ordering from physical noise strength and exposes optimization as a confound. We find no consistent natural-correlation advantage beyond stronger iid in this regime. Three seeds (including the screening seed) do not establish equivalence or a reliable permutation benefit; frozen swaps do not rule out exploration-history effects. The KL experiment cannot attribute the loss to fewer updates alone. Calibration is local to the BC policy; other training horizons and strengths remain open.

Sources: DPPO [Ren et al., 2024](https://arxiv.org/abs/2409.00588v3); [three-seed results](../checks/results/square-screen/replication-progress.json), [frozen crossover](SQUARE_CROSSOVER_PROTOCOL.md), [KL ablation](KL_BUDGET_PROTOCOL.md). Full protocols and additional diagnostics: [expanded report](FINAL_REPORT.md).
