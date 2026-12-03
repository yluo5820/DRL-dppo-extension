# Environment status

The Mac environment in `local-tools.txt` is for CPU model and configuration checks. It does not include a simulator or establish reproducibility of GPU training.

`bootstrap_cluster.sh` prepares a Linux x86_64 / NVIDIA environment using Python 3.10. Cluster validation is tracked in `docs/CLUSTER.md` and `checks/results/cluster-jobs.json`. The upstream README explicitly allows Python 3.10 when Furniture-Bench is not used. We start with state-based Robomimic Can / Square; Gym Hopper is optional plumbing validation. Kitchen and Furniture-Bench require separate environments and are outside this bootstrap.

```bash
# Run on an internet-enabled Linux node after loading the school's Conda module.
bash scripts/bootstrap_cluster.sh robomimic
conda activate "$PWD/.conda-dppo"
source scripts/paths.sh
python scripts/preflight.py --suite robomimic --require-cuda
```

The Robomimic bootstrap installs upstream core dependencies and pinned Robomimic/Robosuite dependencies. D4RL and mujoco-py are installed only for the separate Gym route: installing mujoco-py without its legacy binary breaks Robomimic's optional import even though Robosuite 1.4.1 uses the modern binding. The bootstrap does not change shell startup files or existing environments. Set `DPPO_CONDA_PREFIX` before running to choose another environment path; set `DPPO_DATA_DIR` and `DPPO_LOG_DIR` to persistent scratch/project storage before sourcing `paths.sh`.

The compatibility constraints include NumPy 1.26.4, Cython 0.29.37, MuJoCo Python bindings 2.3.7, PyTorch 2.4.0, torchvision 0.19.0, Protobuf 5.29.6, and TensorBoard 2.17.1. The latter two prevent a dependency conflict observed on ICE. Upstream pins PyTorch and Robosuite 1.4.1 but leaves Robomimic's Git revision floating. We pin Robomimic commit `8c0f8109becece637d80c3819effc48a920fcd7d`: v0.3 plus its [official July 4, 2023 MuJoCo import fix](https://github.com/ARISE-Initiative/robomimic/commit/8c0f8109becece637d80c3819effc48a920fcd7d). The initial plain-v0.3 attempt failed because it unconditionally imported mujoco-py. These are recorded compatibility choices, **not a claim that the paper used this exact environment**. Preserve the generated dependency freeze and source-bundle hashes.

ICE CPU smoke `7473599` passed installation, simulator rollouts, PPO updates, and checkpoint reload. Its complete freeze is preserved with the run evidence; `ice-validated-transitive-constraints.txt` additionally constrains subsequent Robomimic installations to the 90 observed package versions. Robosuite's tag is resolved to commit `c848ca848020d0c4ccdd10c5056bd06f2a195ba2`. CUDA verification remains a separate GPU gate.

Gym/D4RL additionally needs the legacy MuJoCo 2.1 binary. Install it with `bash scripts/install_mujoco.sh`, then source `scripts/paths.sh` again. The Python package `mujoco` and the legacy `mujoco210` binary are different components. Cluster-provided compiler, OpenGL, GLEW, OSMesa/EGL and NVIDIA runtime libraries may be necessary; use the school's modules instead of assuming administrator access. A successful import is weaker than a successful rollout.

# Offline compute nodes and provenance

Prepare assets once on a node with internet access before a Slurm array. This avoids races downloading the same checkpoint from multiple workers:

```bash
bash scripts/run_experiment.sh prepare --suite robomimic --task can
bash scripts/run_experiment.sh smoke --suite robomimic --task can --seed 0
bash scripts/run_experiment.sh finetune --suite robomimic --task can --seed 0
```

`--dry-run` resolves the configuration and prints asset locations without downloading, creating run directories, or executing training. The runner refuses to start when required assets have not been staged. `prepare --stage pretrain` stages demonstrations. Google Drive availability and download quotas remain to be checked on the cluster; no asset-download success is implied by dry-run.

Each executed run gets a new directory under `$DPPO_LOG_DIR/launches/` containing the exact resolved configuration, source config path, upstream SHA and diff/status, Python/platform, `pip freeze`, observed asset SHA256 values, seed, GPU report, exit status and console output. The saved configuration is the one passed to upstream. Asset hashes record the files actually used; they are not authenticated hashes published by the authors. Do not launch two runs with the same explicit `--run-dir`.

Evaluation requires an explicit checkpoint and denoising setting:

```bash
# BC checkpoint: use 0. Fine-tuned checkpoint: use the run's ft_denoising_steps (normally 10 here).
bash scripts/run_experiment.sh eval --suite robomimic --task can \
  --checkpoint /absolute/path/to/state_150.pt --ft-denoising-steps 10 --seed 100
```

The smoke configuration uses 2 environments, 4 iterations, no critic-only warmup, and 1 PPO epoch. Iteration 0 evaluates and later iterations update the actor. Rollout length allows an episode to finish. It changes the training budget and is only a functional check, never a baseline result.

The full baseline retains the author's configuration. Can/Square use 50 simulator workers. If fewer CPU cores are available, explicitly lower `env.n_envs` and increase `train.n_steps` so `n_envs × n_steps × act_steps` remains approximately fixed; record this deviation. Do not silently reduce the data per PPO iteration. The Slurm example deliberately leaves account/partition and resource requests to the actual site. Submit from the project root, with the tested environment activated, and use `DPPO_PREFLIGHT_SUITE=gym` when launching Hopper.

```bash
# Replace account/partition and choose resources permitted by your allocation.
sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION --gres=gpu:1 \
  --cpus-per-task=50 --mem=64G --time=04:00:00 --array=0-2 \
  --output=slurm-%A_%a.out scripts/slurm_job.sh finetune --suite robomimic --task can
```

The wall-time and memory above are example requests, not estimates measured on the school cluster. Run a pilot before scheduling the experiment matrix. Do not submit from a compute node that prohibits nested job submission.
