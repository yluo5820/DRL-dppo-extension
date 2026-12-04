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

| Job | Work | Verified completion |
| --- | --- | --- |
| 7514315 | Square preparation | Passed, 13m33s |
| 7514323, tasks 0–3 | Can iid / correlated / permuted / scaled audits | All passed; 6,000 full evaluation episodes |
| 7514324, tasks 0–4 | Square upstream / iid / correlated / permuted / scaled | All passed; training, 200-episode evaluations, and 7,500 full audit episodes |

Local Can/Square model checks, Square BC/RL evaluation loading, endpoint-KL checks, analytical episode metrics, Python compilation, and shell syntax checks passed before submission. All cluster campaign receipts subsequently passed. The last seed-0 Square run finished December 3 at 20:55 EST. Raw episode success and return agree with saved summaries, and paired identifiers and initial observations match across arms and checkpoints. The local `checks/results/cluster-jobs.json` records scheduler observations.

## Replication protocol for seeds 1 and 2

Recorded December 3 after inspecting seed 0 and before running the additional training seeds. Repeat **all five arms** for seeds 1 and 2, giving three training seeds per method when combined with the initial screen. This retains both the original DPPO reference and controlled iid reference alongside the correlated, permuted, and stronger-iid comparisons.

Reuse the exact immutable v11 source bundle and successful Square preparation receipt. Keep rho 0.1, permutation [0,2,1,3], and calibrated iid amplitude **1.1** fixed. Do not recalibrate on new training seeds. The calibration's fresh-start scaled/correlated physical variance ratio was 1.035; this measures the BC checkpoint, not later policies.

Each new run keeps the original 31-iteration / 2.16M-interaction budget and 201-iteration scheduler cycle. The 200-episode final evaluation and 500-episode audits at checkpoints 10/20/30 retain the same evaluation seeds as seed 0, including the stochastic branch probes. Reusing evaluation conditions permits comparisons across trained policies; episodes remain nested within each training seed.

Primary comparison: correlated versus stronger iid, using normalized success-curve area over 0–2.16M interactions and final paired-audit success. The permutation tests whether natural temporal ordering matters. Report individual training-seed outcomes and equal-weight averages across seeds, with seed-0 screening identified separately from the two replications. Secondary outcomes are return, capped time to success, exploration dispersion, and end-of-update KL tails. Check whether seed 0's early correlated KL spike and permutation lead recur; do not select the best checkpoint or discard unsuccessful seeds.

Submit one ten-task array, at most two concurrent. Task IDs 0–4 map to seed 1 and IDs 5–9 to seed 2; within each group the order is upstream / iid / correlated / permuted / scaled. Each task requests one NVIDIA GPU, 16 CPUs, 64 GiB, and a six-hour limit, matching seed 0. `scripts/ice_square_replicates.sh` only chooses the arm, seed, and fresh output directory; the training implementation remains the already tested v11 bundle. This adds 21.6M training interactions and 15,000 audit episodes in total.

Replication array **7525344** was submitted December 3 at 21:54 EST and is awaiting allocation at the recorded queue check. The successful preparation is reused directly; no pending preparation dependency is required. The array wrapper SHA256 is `cc1bf719fc8140ad54591a2d3d11aaf6cb09b3b40fa1441afde4c35d317dee47`. Local tests verified all ten arm/seed mappings and rejected an invalid task index.

## Seed 2 infrastructure recovery on December 4

Array 7525344 completed all five seed-1 campaigns. Seed-2 original DPPO completed training and checkpoint verification but failed when creating its evaluation directory with `Disk quota exceeded`. Seed-2 iid failed to create its final checkpoint. The other three seed-2 tasks failed during launch before producing campaign directories. None is a completed negative learning result.

A live write probe reproduced the quota error. The scratch metadata server holding the project had exhausted its allocated file quota even though the aggregate account quota still showed headroom. The account cannot choose a different directory metadata-server layout. Recovery outputs now use a dedicated folder in the existing course shared NFS allocation, which reported approximately 215 GiB available on December 4. This is free space shared by the class, not a personal reservation. Environments and package caches remain node-local. Existing results were neither removed nor overwritten.

The initially selected home recovery directory was relocated before any recovery task started. Its original path now links to the shared-storage directory, preserving the existing array submission and arguments. The wrapper checksum, resolved output filesystem, and flushed write probe passed before the array was released. The local cluster notes record the canonical paths; new persistent outputs should use the course allocation rather than the quota-constrained personal scratch or home filesystem.

Recovery array **7537507** uses the exact original v11 source bundle. Task 0 performs the original-DPPO 200-episode evaluation; task 1 audits its existing checkpoints 10/20/30. Tasks 2–5 run iid / correlated / permuted / scaled from the original BC checkpoint with training seed 2 and the unchanged protocol. IID is restarted because its final checkpoint is absent and the upstream checkpoint format does not save optimizer state for exact continuation. The failed attempt remains recorded. The two original-DPPO evaluation tasks jointly complete its unfinished campaign; its training is not repeated.

The recovery array requests the same GPU/CPU/memory/time settings and two-task concurrency cap. All six dispatch mappings were tested locally, and source/wrapper hashes were verified after transfer. The recovery wrapper SHA256 is `2ea12f5957aac1634eca7a97979f5acd521fc11041c8fdd74ce6c17a9df757c4`. Outcome analysis includes only completed training seeds and identifies infrastructure retries separately.

## Verified completion — December 4, 2026

All six recovery tasks completed with exit code 0. Original-DPPO evaluation took 7m02s and its checkpoint audit took 26m34s. The iid, correlated, permuted, and stronger-iid campaigns took 1h38m10s, 1h39m23s, 1h38m24s, and 1h38m21s respectively. The last task finished at **12:26:55 EST**. No DRL jobs remained queued or running at the 16:33 EST check; shared storage reported about 210 GiB available.

Retrieved metadata verifies every stage of the four controlled campaigns, all five final training-checkpoint checks, five 200-episode evaluations, and all five paired-audit completion receipts. Every audit checkpoint contains 500 episodes and the same initial-observation hash as seeds 0 and 1. Seed-2 final successful-episode counts are original DPPO **372**, iid **361**, correlated **391**, permuted **381**, and stronger iid **371**, each out of 500. Original DPPO combines its preserved training record with the successful recovery evaluation/audit; its original failed campaign receipt is retained.

All 15 planned Square runs now have completed results. The [three-seed summary](../checks/results/square-screen/replication-progress.json) reports the prespecified comparisons and recovery verification. The infrastructure failures remain recorded above. The [research plan](RESEARCH_PLAN.md) records interpretation and the remaining mechanism analysis.
