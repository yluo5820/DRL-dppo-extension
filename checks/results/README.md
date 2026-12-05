# Result inventory

These are compact artifacts from the completed Can study and three-seed Square study. Can has one completed training seed per arm; all five Square methods have completed seeds 0, 1, and 2, including seed-2 infrastructure recovery. Episode intervals describe evaluation of a fixed policy; they do not measure variation across training seeds.

| Location | Contents |
| --- | --- |
| `controlled-analysis/analysis.json` | Matched-budget learning curves, final evaluations, KL summaries, and interpretation limits |
| `controlled-analysis/update-series.json` | Per-update controlled-run diagnostics |
| `controlled-analysis/policy-differences.json` | Checkpoint hashes and common-state/common-noise policy comparisons |
| `controlled-analysis/common-noise-actions.npz` | Arrays used in the functional policy comparison |
| `controlled-analysis/learning-and-kl.png` and `.pdf` | Learning and KL figures |
| `square-screen/replication-progress.json` | Per-seed results for all three completed Square seeds, equal-weight descriptive averages, and recovery verification |
| `square-screen/mechanisms/` | Three-seed paired behavior, learned exploration, PPO diagnostics, covariance calculations, source hashes, and PNG/PDF figures |
| `square-screen/kl-budget-setup/` | Frozen KL-threshold selection from 156 v11 update measurements and local validation evidence |
| `square-screen/crossover/` | Completed 39-condition frozen crossover: 12,480 continuations, paired reset-bootstrap intervals, common-state denoising drift, and PNG/PDF figure |
| `square-screen/analysis.json` | Completed Can/Square checkpoint audits, paired episode comparisons, Square curves, and endpoint KL summaries |
| `frozen-summary/` | Frozen-policy summary exports with source hashes; cluster output paths removed, numerical findings unchanged |

The local workspace also holds `checks/results/cluster/` with raw run evidence, selected checkpoints, arrays, receipts, and configuration files, plus `checks/results/cluster-jobs.json` for scheduler observations. Those operational files are not published in Git. The Can/Square audits and Square replication batch have completed, and their summaries are included under `square-screen/`.

`scripts/analyze_controlled.py` and `scripts/compare_pilot_policies.py` generated the controlled artifacts from those local raw inputs. To recompute them, obtain the corresponding run evidence and checkpoints from the project owner, or reproduce the runs using the recorded protocols. A fresh clone can inspect the published summaries and figures without the raw inputs.

`scripts/analyze_square_crossover.py` verifies and analyzes the v12 export in the ignored local directory `checks/results/square-crossover-v12/`. Its `completed-metadata.json` and `raw/` directory contain the original receipts, reference banks, transition means, continuation metrics, and SHA256 export manifest. Full action histories remain on the cluster. The published crossover intervals resample the same 20 reference reset trajectories jointly across noise draws, branch times, samplers, and saved actors; they are not confidence intervals across independent training seeds.
