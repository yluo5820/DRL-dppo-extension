# Result inventory

These are compact artifacts from the completed Can study and three-seed Square study. Can has one completed training seed per arm; all five Square methods have completed seeds 0, 1, and 2, including seed-2 infrastructure recovery. Episode intervals describe evaluation of a fixed policy; they do not measure variation across training seeds.

| Location | Contents |
| --- | --- |
| `square-screen/baseline-comparison/` | Verified released-code baseline configurations and full curves, approximate paper Figure 5 readings with attribution, comparison figures, and final Square summary figure |
| `controlled-analysis/analysis.json` | Matched-budget learning curves, final evaluations, KL summaries, and interpretation limits |
| `controlled-analysis/update-series.json` | Per-update controlled-run diagnostics |
| `controlled-analysis/policy-differences.json` | Checkpoint hashes and common-state/common-noise policy comparisons |
| `controlled-analysis/common-noise-actions.npz` | Arrays used in the functional policy comparison |
| `controlled-analysis/learning-and-kl.png` and `.pdf` | Learning and KL figures |
| `square-screen/replication-progress.json` | Per-seed results for all three completed Square seeds, equal-weight descriptive averages, and recovery verification |
| `square-screen/mechanisms/` | Three-seed paired behavior, learned exploration, PPO diagnostics, covariance calculations, source hashes, and PNG/PDF figures |
| `square-screen/kl-budget-setup/` | Frozen KL-threshold selection from 156 v11 update measurements and local validation evidence |
| `square-screen/kl-budget/` | Completed six-run KL-budget study: all three seeds, v11 comparisons, paired intervals, actual update counts, shared-state drift, and PNG/PDF figure |
| `square-screen/crossover/` | Completed 39-condition frozen crossover: 12,480 continuations, paired reset-bootstrap intervals, common-state denoising drift, and PNG/PDF figure |
| `square-screen/analysis.json` | Completed Can/Square checkpoint audits, paired episode comparisons, Square curves, and endpoint KL summaries |
| `frozen-summary/` | Frozen-policy summary exports with source hashes; cluster output paths removed, numerical findings unchanged |

The local workspace also holds `checks/results/cluster/` with raw run evidence, selected checkpoints, arrays, receipts, and configuration files, plus `checks/results/cluster-jobs.json` for scheduler observations. Those operational files are not published in Git. The Can/Square audits and Square replication batch have completed, and their summaries are included under `square-screen/`.

`scripts/analyze_controlled.py` and `scripts/compare_pilot_policies.py` generated the controlled artifacts from those local raw inputs. To recompute them, obtain the corresponding run evidence and checkpoints from the project owner, or reproduce the runs using the recorded protocols. A fresh clone can inspect the published summaries and figures without the raw inputs.

`scripts/analyze_square_crossover.py` verifies and analyzes the v12 export in the ignored local directory `checks/results/square-crossover-v12/`. Its `completed-metadata.json` and `raw/` directory contain the original receipts, reference banks, transition means, continuation metrics, and SHA256 export manifest. Full action histories remain on the cluster. The published crossover intervals resample the same 20 reference reset trajectories jointly across noise draws, branch times, samplers, and saved actors; they are not confidence intervals across independent training seeds.

`scripts/analyze_kl_budget.py` uses `checks/results/square-kl-budget-v13/completed-metadata.json` and its verified `raw/` export, plus the original v11 episode arrays and v12 shared denoising bank/BC means. It reconstructs evaluation outcomes, preserves paired comparisons against v11, checks all six completion receipts, and summarizes enforcement, monitor-bank drift, and actual actor proposals. The earlier `kl-budget-setup/progress.json` remains the explicitly dated two-seed snapshot; the complete results are in `kl-budget/analysis.json`.

`scripts/analyze_kl_update_counts.py` links those verified per-round actor counts to the v11/v13 paired checkpoint scores and v12/v13 BC drift. It produces `square-screen/kl-budget/update-count-analysis.json` and `update-count.png`/`.pdf`, including phase timing and leave-one-run-out sensitivity. The six adaptive arm/seed observations support descriptive associations, not a causal estimate of how much performance loss fewer updates explain.

The [final report](../../docs/FINAL_REPORT.md) and [PDF](../../output/pdf/dppo-correlated-noise-final-report.pdf) synthesize these records. `scripts/compare_paper_baselines.py` checks the saved baseline configurations/source manifests and reconstructs their curves; its approximate paper readings require the versioned PDF render described in [the baseline comparison](../../docs/BASELINE_COMPARISON.md). `scripts/plot_final_results.py` uses the public replication summary. `scripts/render_final_report.py` renders the editable Markdown with ReportLab and Pillow; it does not recompute experiment outcomes.
