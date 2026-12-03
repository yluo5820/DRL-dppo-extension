# Square study and paired Can checkpoint audit

Recorded December 3, 2026, before Square outcomes. The user authorized proceeding and asked for decisive execution without excessive planning gates. Run valid experiments through unfavorable or inconclusive performance; stop only on execution, numerical, or data-integrity failures. Calibration mismatch is reported and limits interpretation but does not automatically block this Square screen.

## Can checkpoint audit

Use the four completed controlled seed-0 runs, checkpoints 10, 20, and 30. Evaluate each on 500 explicit reset seeds 600000–600499 with the common original low-noise evaluation sampler. Use 20 environment workers and sample-batch seeds 620000 onward, held constant across arms/checkpoints. Initial observations are checked across checkpoints and saved for cross-arm verification. Full 300-step episodes are retained, including failures.

Save episode identifiers, initial observations, reward/action sequences, EEF positions, and primitive EEF path lengths. Compute the original success criterion (at least one fully successful four-action chunk), episode return, first successful chunk, success lost after initial attainment, final-chunk and last-five-chunk success, and action roughness within and across chunks. First-success timing is the upper boundary of the first fully successful chunk; failures are censored at 300 steps. Report success-conditioned timing separately from the capped all-episode mean.

For each checkpoint, also probe its actual stochastic training sampler on 20 starting states (700000–700019), eight noise draws (sample seeds 820000–820007), for 40 physical steps. This tests whether physical dispersion matching from the BC checkpoint survives training. It is not itself a measure of useful exploration. Reset jumps are excluded from motion statistics.

The audit uses CPU allocations and does not retrain Can policies. Source checkpoints remain immutable. These 6,000 full evaluation episodes describe existing policies; they do not replace independent training seeds.

## Square screen

Preserve the official state-observation MLP configuration and released state_8000 checkpoint. Square uses a larger 1024-wide network with conditioning MLP and time dimension 32, unlike the Can network. Keep 50 environments, 400 rollout decisions, action horizon four, 20 DDPM stages, ten trainable stages, the released optimizer settings, and the original 201-iteration scheduler cycle. Run iterations 0–30: four evaluation iterations and 27 training iterations = **2,160,000 primitive training interactions per arm**.

Five seed-0 arms: original released DPPO, matched unbounded-Gaussian iid, rho=0.1 correlation, permutation [0,2,1,3], and independent noise with task-calibrated amplitude. Use the same controlled likelihood conventions as Can. Keep the original DPPO source unchanged. The controlled mean-density-ratio normalization remains the DPPO-style factor 1/(4×7).

Preparation runs the Square mathematical/model checks, one correlated simulator smoke with checkpoint verification and reload, a two-episode richer-audit smoke, a 200-episode starting BC evaluation, and physical-noise calibration. BC performance is measured without a headroom pass/fail threshold. The existing calibration grid is evaluated on 20 starts/eight repeats and its chosen scale is checked on 40 fresh starts/12 repeats. Selection never uses rewards. If the fresh physical variance ratio misses the 15% approximate-match tolerance, preserve that observation and continue with the calibration-selected scale; do not silently tune on validation starts.

Each pilot saves checkpoints 0,10,20,30, verifies finite weights/frozen base/updated actor, and runs the standard 200-episode final evaluation. It then runs the same paired richer audit at checkpoints 10,20,30, with 500 full 400-step episodes each and learned-policy exploration probes. Evaluation seeds and sampling conventions are paired across Square arms; the task remains distinct from Can.

## KL instrumentation

Existing within-update exact conditional KL and clip/gradient/parameter-drift summaries are retained. New diagnostics evaluate exact conditional KL **after** the full PPO update on up to 128 deterministically spaced transitions from each rollout split. The same bank is held fixed within that update; it changes with each new rollout. Save mean, median, 95th/99th percentiles, maximum, and sample count. The diagnostic consumes no extra random draws and does not change the PPO objective or update schedule. It uses each arm's actual covariance and visited states, not a shared task-wide reference bank or marginal action KL.

## Resources and interpretation

Can audit: four CPU tasks with at most two concurrent, 8 CPUs/32 GiB/two hours each. Square preparation: 16 CPUs/64 GiB/90 minutes. Square pilots: five tasks, at most two concurrent, one NVIDIA GPU/16 CPUs/64 GiB/six hours each. These are allocation ceilings, not runtime predictions. All environments and source checkouts remain in node-local temporary storage; persist assets, checkpoints, metrics, and compressed source provenance in the existing project directory.

The first analysis will compare matched-budget success/return curves, per-episode failure overlap and timing, physical dispersion after adaptation, and end-of-update KL tails. Treat a benefit, a cost, or no discernible temporal effect as an outcome. Select the next replication based on which comparison resolves the mechanism question, not simply whichever single-seed score is largest. No broad correlation sweep is planned.

## Submission record — December 3, 2026

Immutable source: `bundles/source-square-audit-v11.tar.gz`, SHA256 `881bb54c25fc2176bb1c5ea2e1b45764fdf459f9d6ea07d74c4ce6ca61634187`. Square normalization and the released BC checkpoint were staged and hashes verified on ICE.

| Job | Work | Last observed state |
| --- | --- | --- |
| 7514315 | Square preparation | Pending resources |
| 7514323, tasks 0–3 | Can iid / correlated / permuted / scaled audits | First two running; remaining tasks wait for concurrency slots |
| 7514324, tasks 0–4 | Square upstream / iid / correlated / permuted / scaled | Pending `afterok:7514315` |

Local Can/Square model checks, Square BC/RL evaluation loading, endpoint-KL checks, analytical episode metrics, Python compilation, and shell syntax checks passed before submission. Simulator/audit integration is verified inside the allocations. These are submission records, not completed results; `checks/results/cluster-jobs.json` records subsequent observations.

Startup observation: both initial Can allocations passed import preflight and created their simulator workers. IID checkpoint 10 completed its first 20 full episodes without rollout/data assertions; the full audit and learned-policy branch probes are still in progress.
