# DPPO exploration study

A course project reproducing [Diffusion Policy Policy Optimization](https://arxiv.org/abs/2409.00588) and testing whether temporal structure in diffusion noise makes exploration more useful for reinforcement learning.

**Combined project report:** [four-page report](output/pdf/dppo-combined-project-report.pdf), integrating the baseline, fixed temporal-noise study, learned per-stage correlation, and one-step distillation. It uses a single-column layout organized around background, modifications, experimental setup, results, and discussion. The editable LaTeX/BibTeX project is maintained separately in [Overleaf](https://www.overleaf.com/project/6b1acd50a786b1711b8e1e8d). The synthesis uses main revision `f0baa68` and the one-step branch at [`b097f42`](https://github.com/yluo5820/DRL-dppo-extension/tree/b097f42); those experiments retain separate controls and budgets.

**For the group report, start with the one-page [correlated-noise section](docs/CORRELATED_NOISE_SECTION.md) ([PDF](output/pdf/dppo-correlated-noise-section.pdf)) and the separate one-page [baseline section](docs/BASELINE_SECTION.md) ([PDF](output/pdf/dppo-baseline-section.pdf)).** Both are working sections for integration; teammates can extend the baseline independently. The [expanded report](docs/FINAL_REPORT.md) ([seven-page PDF](output/pdf/dppo-correlated-noise-final-report.pdf)) preserves the detailed evidence. The scoped correlated-noise investigation is complete. The [research plan](docs/RESEARCH_PLAN.md) retains its goals, stopping criteria, and independent future directions for teammates.

## Current findings and work

One full Can baseline and four controlled Can pilots have completed from the released behavior-cloning checkpoint, all with training seed 0. The full baseline reached 98.5% success after 8.1M training interactions. At the pilots' 1.62M budget, correlated noise and physically calibrated stronger iid noise have identical observed learning-curve area and final success counts, despite different learned policies. We have not established a temporal-correlation advantage.

Strong correlation increased frozen physical exploration but damaged frozen success. Equal injected coordinate variance did not mean equal physical exploration strength. That motivates separating temporal ordering, noise strength, and PPO update geometry.

The paired Can audits and all three seeds of the five-arm Square study have completed. At 2.16M training interactions per run, mean final success is original DPPO 74.67%, controlled iid 72.33%, correlated 75.73%, permuted 77.40%, and stronger iid 75.67%. Correlation and stronger iid have nearly identical mean final success; correlation has lower mean learning-curve area and return. This provides no consistent temporal-correlation benefit despite substantial task headroom. Seed-2 file-quota failures were recovered with unchanged code and settings on the existing course shared storage. See the [research plan](docs/RESEARCH_PLAN.md) for findings and the [execution protocol](docs/SQUARE_AND_AUDIT_PROTOCOL.md) for settings and job records.

The [mechanism analysis](docs/SQUARE_MECHANISM_ANALYSIS.md) finds lower early physical spread under permutation and no consistent explanation from average PPO update size. The subsequent [frozen crossover](docs/SQUARE_CROSSOVER_PROTOCOL.md#completed-results--december-4-2026) completed all 12,480 continuations on December 4. At fixed weights and common starting states, permuted noise changes acquisition success by only +0.78 / +0.07 percentage points at steps 80 / 200, with paired intervals including zero and no clear advantage over stronger iid. Permuted-trained final policies have 15.6% more mean cumulative drift from BC under a shared metric. The six-run KL-budget follow-up also completed: mean natural/permuted success falls to **66.20% / 68.20%**, versus 75.73% / 77.40% uncapped. The cap reduces actor steps and common-input drift, while the small average permutation lead remains uncertain. See the [completed KL-budget report](docs/KL_BUDGET_PROTOCOL.md#completed-results--december-5-2026).

![Can learning curves and conditional KL diagnostics](checks/results/controlled-analysis/learning-and-kl.png)

The [actor-update analysis](docs/KL_BUDGET_PROTOCOL.md#actor-update-analysis--december-5-2026) finds that fewer updates plausibly contribute to the KL-cap losses, but do not establish their cause. Five of six runs stop after their first actor proposal in the first learning round. Count correlates with final success, while its relationship to the loss against each uncapped control is sensitive to one run. No consistent natural-correlation benefit beyond stronger iid has been demonstrated in the tested regime. The [paper-to-run comparison](docs/BASELINE_COMPARISON.md) finds close descriptive agreement with Figure 5's overlapping baseline curves, with documented evaluation and scope differences. The final report completes the investigation at this scope. One fixed actor-count control remains optional and unsubmitted.

## Reading map

| Document | Purpose |
| --- | --- |
| [Presentation revision guide](docs/PRESENTATION_REVISION_PLAN.md) | Feedback ownership, slide-by-slide visual changes, replacement speaker notes, reviewer Q&A, and two proposed project slides with chart assets |
| [Combined project report](output/pdf/dppo-combined-project-report.pdf) / [LaTeX project](https://www.overleaf.com/project/6b1acd50a786b1711b8e1e8d) | Four-page course report with all three directions, references, comparison boundaries, and discussion |
| [Correlated-noise section](docs/CORRELATED_NOISE_SECTION.md) / [PDF](output/pdf/dppo-correlated-noise-section.pdf) | One-page contribution for the group report: controls, primary figure, KL table, and conclusions |
| [Baseline section](docs/BASELINE_SECTION.md) / [PDF](output/pdf/dppo-baseline-section.pdf) | Separate one-page baseline draft for teammates to revise and extend |
| [Expanded report](docs/FINAL_REPORT.md) / [PDF](output/pdf/dppo-correlated-noise-final-report.pdf) | Detailed findings, mechanism analysis, supported conclusions, and limits |
| [Paper-to-run baseline comparison](docs/BASELINE_COMPARISON.md) | Figure/configuration mapping, approximate matched-budget curves, and reproduction scope |
| [Research plan](docs/RESEARCH_PLAN.md) | Overall goals, progress, next experiments, and potential future directions |
| [Can learning and KL analysis](docs/CAN_PILOT_ANALYSIS.md) | Evidence behind the current conclusions |
| [Square and audit protocol](docs/SQUARE_AND_AUDIT_PROTOCOL.md) | Current experiment settings and measurements |
| [Square mechanism analysis](docs/SQUARE_MECHANISM_ANALYSIS.md) | Three-seed exploration, behavior, covariance geometry, and PPO evidence |
| [Covariance crossover protocol and results](docs/SQUARE_CROSSOVER_PROTOCOL.md) | Completed frozen-policy experiment, paired comparisons, drift analysis, and next test |
| [KL-budget experiment](docs/KL_BUDGET_PROTOCOL.md) | Completed six-run natural/permuted comparison; performance losses, constraint diagnostics, and provenance |
| [Controlled Can protocol](docs/CONTROLLED_PILOT.md) | Completed four-arm pilot design |
| [Research notes](docs/RESEARCH_NOTES.md) | Literature review, mathematical details, and earlier decisions |
| [Environment notes](environment/README.md) | Dependency versions, simulator setup, and evaluation conventions |
| [Result inventory](checks/results/README.md) | Included evidence and how it relates to local raw runs |

The compact PDFs are generated from the editable Markdown sections. With ReportLab and Pillow installed, regenerate them using:

```bash
python3 scripts/render_final_report.py --compact --source docs/CORRELATED_NOISE_SECTION.md --output output/pdf/dppo-correlated-noise-section.pdf
python3 scripts/render_final_report.py --compact --source docs/BASELINE_SECTION.md --output output/pdf/dppo-baseline-section.pdf
```

Running the renderer without arguments regenerates the expanded report.

## Experimental per-step correlation

The [independent report](docs/LEARNABLE_TEMPORAL_CORRELATION.md) compares four policies
across three Square training seeds. The [PDF](output/pdf/dppo-learnable-temporal-correlation.pdf)
includes the learning curves, final policy audits and learned correlations.

`--noise-arm learned-per-step` learns one AR(1) correlation per fine-tuned DDPM timestep.
Each coefficient starts at zero and uses `0.95 * tanh(raw_rho)`. Earlier frozen
transitions use the controlled iid sampler. Sampling and scoring share the same
AR(1) conditional Gaussians. The actor and correlations share an AdamW step and
the existing PPO ratio `exp(joint_logratio / (horizon_steps * action_dim))`.
The common low-noise evaluation sampler is used for comparing learned policies.
The fixed-correlation results below and in the reports predate this variant.

With the training environment active and task assets prepared, run the CPU checks:

```bash
source scripts/paths.sh
python checks/learned_rho.py --task can
python checks/learned_rho.py --task square
bash scripts/run_experiment.sh smoke --task can --noise-arm learned-per-step --override device=cpu
```

Each training run records `rho_by_ddpm_t` in `update-diagnostics.jsonl`, ordered
from timestep zero (the final denoising transition) upward. Checkpoints store the
untransformed vector as `model["raw_rho"]`.

Pass `--wandb-entity ENTITY` to enable logging to your W&B workspace. The runner uses
the task's upstream W&B project by default; select another with
`--override wandb.project=PROJECT`. The learned arm logs `rho/t0` through
`rho/t9` alongside PPO metrics. Set `WANDB_MODE=offline` to test logging locally.

For matched comparisons, `matched-iid` fixes rho at zero, `fixed-late` fixes
it at 0.1 on the fine-tuned steps, and `learned-shared` fits one scalar across
those steps. All three use the same sampler, likelihood and PPO ratio path as
`learned-per-step` and use independent noise on earlier steps. The historical
`correlated` arm applies its fixed correlation to every reverse step.

## Get the pinned source

```bash
git clone https://github.com/yluo5820/DRL-dppo-extension.git
cd DRL-dppo-extension
python3 scripts/setup_upstream.py
```

The setup script downloads official DPPO into `external/dppo` at `cc7234ad7ff39a8f32de3af903606723a16f0648`. It verifies an existing checkout without changing it. The upstream source remains separate and unmodified; [UPSTREAM.json](UPSTREAM.json) records provenance and [third-party notices](THIRD_PARTY_NOTICES.md) records attribution. The pinned public release is not asserted to be the exact revision behind every paper figure.

## Local model checks

The local environment is for configuration and CPU model checks, without a robot simulator. The tested Mac setup used Python 3.12.2, Torch 2.4.0, and NumPy 1.26.4.

```bash
python3 -m venv .venv-tools
.venv-tools/bin/python -m pip install -r environment/local-tools.txt
.venv-tools/bin/python scripts/experiment.py prepare --suite robomimic --task can
.venv-tools/bin/python scripts/experiment.py prepare --suite robomimic --task square
.venv-tools/bin/python checks/correlated_ppo.py --task can
.venv-tools/bin/python checks/correlated_ppo.py --task square
.venv-tools/bin/python checks/episode_metrics.py
DPPO_PYTHON="$PWD/.venv-tools/bin/python" bash scripts/run_experiment.sh smoke --suite robomimic --task can --dry-run
```

Reuse an existing environment and assets when available. The checks cover density/gradient agreement, sampling, exact conditional KL, checkpoint parity, and episode metrics. Passing them is an implementation check, not a task-performance result. `checks/eval_loading.py` additionally checks BC/RL loading after the task assets are prepared.

## Linux training and evaluation

Use Linux x86_64 with Conda and an allocated NVIDIA GPU for training. Read [the environment notes](environment/README.md) for simulator compatibility choices and Slurm examples.

```bash
bash scripts/bootstrap_cluster.sh robomimic
conda activate "$PWD/.conda-dppo"
source scripts/paths.sh
python scripts/preflight.py --suite robomimic --require-cuda

# Stage released assets before compute jobs.
bash scripts/run_experiment.sh prepare --suite robomimic --task can
bash scripts/run_experiment.sh smoke --suite robomimic --task can --seed 0
bash scripts/run_experiment.sh finetune --suite robomimic --task can --seed 0
```

Replace `can` with `square` for the second task. The smoke run deliberately shrinks the budget and is not a paper reproduction. Normal fine-tuning preserves the released settings unless an override is explicitly supplied. Every run records the resolved config, dependency freeze, source and asset hashes, seed, and exit status in a new output directory.

Evaluate BC with `--ft-denoising-steps 0`; evaluate a trained policy with its training value, normally 10:

```bash
bash scripts/run_experiment.sh eval --suite robomimic --task can \
  --checkpoint /absolute/path/to/state_150.pt --ft-denoising-steps 10 --seed 10000
```

Controlled experiments use `scripts/controlled_campaign.py prepare` followed by `pilot`, with a task-specific preparation receipt. See the fixed protocols before changing budgets or launching arrays. `scripts/slurm_job.sh` is a generic submission entry point. `scripts/ice_job.sh` and `scripts/ice_payload.sh` support disposable node-local environments on PACE ICE; resource settings must fit the submitting account, and `DPPO_CONDA_BASE` can override the default `$HOME/anaconda3` installation.

This project reproduces **fine-tuning from published checkpoints**. Reproducing BC pretraining is separate: the released Can pretraining schedule and the checkpoint selected by its fine-tuning config need reconciliation first.

## Repository contents

`scripts/` contains launchers, calibration, evaluation, and analysis. `experiments/` contains the covariance-aware policy and evaluation adapters. `checks/` contains focused mathematical/model checks and compact results. The original policy uses a normalized PPO surrogate; the controlled arms retain that normalization and use matching Gaussian sampling/scoring.

Downloaded data, weights, environments, raw run logs, and private cluster access notes are excluded from Git. They remain in the local/cluster workspace. The committed JSON summaries and figures support the reported findings; rerunning analyses that consume raw checkpoints or rollouts requires those inputs. Do not overwrite another experiment's output directory or modify the pinned upstream implementation for a new method branch.
