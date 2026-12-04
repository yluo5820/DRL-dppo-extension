# Result inventory

These are compact artifacts from the completed Can study and seed-0 Square screen. Can has one completed training seed per arm; Square now has two, with seed 2 being recovered after infrastructure failures. Episode intervals describe evaluation of a fixed policy; they do not measure variation across training seeds.

| Location | Contents |
| --- | --- |
| `controlled-analysis/analysis.json` | Matched-budget learning curves, final evaluations, KL summaries, and interpretation limits |
| `controlled-analysis/update-series.json` | Per-update controlled-run diagnostics |
| `controlled-analysis/policy-differences.json` | Checkpoint hashes and common-state/common-noise policy comparisons |
| `controlled-analysis/common-noise-actions.npz` | Arrays used in the functional policy comparison |
| `controlled-analysis/learning-and-kl.png` and `.pdf` | Learning and KL figures |
| `square-screen/replication-progress.json` | Per-seed results for the two completed Square seeds and equal-weight descriptive averages |
| `square-screen/analysis.json` | Completed Can/Square checkpoint audits, paired episode comparisons, Square curves, and endpoint KL summaries |
| `frozen-summary/` | Frozen-policy summary exports with source hashes; cluster output paths removed, numerical findings unchanged |

The local workspace also holds `checks/results/cluster/` with raw run evidence, selected checkpoints, arrays, receipts, and configuration files, plus `checks/results/cluster-jobs.json` for scheduler observations. Those operational files are not published in Git. The Can/Square audits have completed, and their summaries are included under `square-screen/`. Additional Square training seeds are a separate replication batch.

`scripts/analyze_controlled.py` and `scripts/compare_pilot_policies.py` generated the controlled artifacts from those local raw inputs. To recompute them, obtain the corresponding run evidence and checkpoints from the project owner, or reproduce the runs using the recorded protocols. A fresh clone can inspect the published summaries and figures without the raw inputs.
