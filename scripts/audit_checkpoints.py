#!/usr/bin/env python3
"""Paired full-episode evaluations and learned-policy exploration probes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/dppo"
sys.path[:0] = [str(ROOT), str(UPSTREAM)]
import numpy as np
import torch
from experiments.episode_metrics import episode_metrics, summarize_episodes
from scripts.experiment import config_for
from scripts.frozen_diagnostics import batched_observation, digest, wilson, write_json

ARMS = ["iid", "correlated", "permuted", "scaled"]


@torch.no_grad()
def evaluate(venv, model, cfg, args, output, reference):
    batches = []
    normalization = np.load(cfg.normalization_path)
    obs_scale = (normalization["obs_max"]-normalization["obs_min"]+1e-6)/2
    def eef(obs):
        return (obs[...,:3]+1)*obs_scale[:3]+normalization["obs_min"][:3]
    for batch in range(args.episodes//args.n_envs):
        seeds = np.arange(args.n_envs)+args.env_seed+batch*args.n_envs
        obs = batched_observation(venv.reset_arg(options_list=[{"seed":int(s)} for s in seeds]))
        initial = obs["state"].copy()
        if reference is not None:
            np.testing.assert_allclose(initial,reference[batch*args.n_envs:(batch+1)*args.n_envs],rtol=0,atol=1e-6)
        torch.manual_seed(args.sample_seed+batch)
        rewards, actions, eef_tracks, distances = [], [], [eef(initial[:,-1])], []
        for step in range(cfg.env.max_episode_steps//cfg.act_steps):
            cond = {"state":torch.as_tensor(obs["state"],dtype=torch.float32,device=args.device)}
            action = model(cond,deterministic=True).trajectories[:,:cfg.act_steps].cpu().numpy()
            nxt, reward, terminated, truncated, infos = venv.step(action)
            nxt = batched_observation(nxt)
            done = terminated | truncated
            assert np.all(done == (step == cfg.env.max_episode_steps//cfg.act_steps-1))
            final = np.stack([i["final_obs"]["state"][-1] if done[j] else nxt["state"][j,-1] for j,i in enumerate(infos)])
            primitive = np.stack([i["full_obs"]["state"] for i in infos])
            track = np.concatenate([obs["state"][:,-1:,:],primitive],axis=1)
            distances.append(np.linalg.norm(np.diff(eef(track),axis=1),axis=-1))
            eef_tracks.append(eef(final)); rewards.append(reward); actions.append(action)
            obs = nxt
        batches.append({"initial":initial,"seeds":seeds,
                        "sample_batch_seed":np.full(args.n_envs,args.sample_seed+batch),
                        "sample_row":np.arange(args.n_envs),
                        "rewards":np.stack(rewards,axis=1),"actions":np.stack(actions,axis=1),
                        "eef_positions":np.stack(eef_tracks,axis=1),"eef_step_distance":np.stack(distances,axis=1)})
        print(f"Audit {output.name}: {(batch+1)*args.n_envs}/{args.episodes} episodes",flush=True)
    data = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    metrics = episode_metrics(data["rewards"],data["actions"],cfg.act_steps,cfg.env.best_reward_threshold_for_success)
    metrics["eef_path_length"] = data["eef_step_distance"].sum(axis=(1,2))
    metrics["eef_net_displacement"] = np.linalg.norm(data["eef_positions"][:,-1]-data["eef_positions"][:,0],axis=-1)
    np.savez_compressed(output/"episodes.npz",**data,**metrics)
    summary = summarize_episodes(metrics)
    summary.update(success_wilson_95=wilson(metrics["success"]),initial_sha256=digest(data["initial"]),
                   mean_eef_path_length=float(metrics["eef_path_length"].mean()),
                   mean_eef_net_displacement=float(metrics["eef_net_displacement"].mean()),
                   time_definition="Upper boundary of first fully successful action chunk; failures censored at episode horizon.")
    return summary, data["initial"]


@torch.no_grad()
def branch_probe(venv, model, cfg, args, output):
    seeds = np.arange(args.n_envs)+args.env_seed+100000
    norm = np.load(cfg.normalization_path)
    obs_scale = (norm["obs_max"]-norm["obs_min"]+1e-6)/2
    endpoints, rewards, reference = [], [], None
    for repeat in range(args.branch_repeats):
        obs = batched_observation(venv.reset_arg(options_list=[{"seed":int(s)} for s in seeds]))
        if reference is None:
            reference = obs["state"].copy()
        np.testing.assert_allclose(reference,obs["state"],rtol=0,atol=1e-6)
        torch.manual_seed(args.sample_seed+200000+repeat)
        total = np.zeros(args.n_envs)
        for _ in range(10):
            cond = {"state":torch.as_tensor(obs["state"],dtype=torch.float32,device=args.device)}
            action = model(cond,deterministic=False).trajectories[:,:cfg.act_steps].cpu().numpy()
            obs,reward,terminated,truncated,_ = venv.step(action)
            obs = batched_observation(obs)
            assert not (terminated|truncated).any()
            total += reward
        endpoints.append(obs["state"][:,-1]); rewards.append(total)
    endpoints = np.stack(endpoints,axis=1)
    physical = (endpoints+1)*obs_scale+norm["obs_min"]
    variance = physical[:,:,:3].var(axis=1,ddof=1).sum(-1)
    np.savez_compressed(output/"branches.npz",initial=reference,seeds=seeds,endpoints=endpoints,
                        eef_variance_trace=variance,episode_return=np.stack(rewards,axis=1))
    return {"starts":args.n_envs,"noise_repeats":args.branch_repeats,"physical_steps":40,
            "initial_sha256":digest(reference),"mean_conditional_eef_variance_m2":float(variance.mean()),
            "sampler":"Each checkpoint's actual stochastic training sampler, including its noise covariance/scale."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-root",type=Path)
    source.add_argument("--run-dir",type=Path)
    p.add_argument("--arm",choices=ARMS+["upstream","matched-iid","fixed-late","learned-shared","learned-per-step"])
    p.add_argument("--task",choices=["can","square"],default="can")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--iterations",type=int,nargs="+",default=[10,20,30])
    p.add_argument("--episodes",type=int,default=500)
    p.add_argument("--n-envs",type=int,default=20)
    p.add_argument("--env-seed",type=int,default=600000)
    p.add_argument("--sample-seed",type=int,default=620000)
    p.add_argument("--branch-repeats",type=int,default=8)
    p.add_argument("--device",default=os.getenv("DPPO_DEVICE","cpu"))
    args = p.parse_args()
    if args.runs_root:
        args.arm = args.arm or ARMS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        args.run_dir = args.runs_root/args.arm/"training"
        args.output = args.output/args.arm
    assert args.episodes>0 and args.n_envs>0 and args.episodes%args.n_envs==0
    assert args.branch_repeats==0 or args.branch_repeats>=2
    args.run_dir,args.output = args.run_dir.resolve(),args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault("DPPO_DATA_DIR",str(ROOT/"data"))
    os.environ.setdefault("DPPO_LOG_DIR",str(ROOT/"log"))
    torch.set_num_threads(1)
    import hydra
    from omegaconf import OmegaConf
    train_cfg = OmegaConf.load(args.run_dir/"provenance/config.yaml")
    assert train_cfg.env_name == args.task
    checkpoints = [args.run_dir/f"checkpoint/state_{itr}.pt" for itr in args.iterations]
    assert all(c.is_file() for c in checkpoints)
    first_args = SimpleNamespace(suite="robomimic",task=args.task,seed=args.env_seed,
                  override=[f"device={args.device}",f"env.n_envs={args.n_envs}","+env.wrappers.multi_step.pass_full_observations=true"],
                  checkpoint=checkpoints[0],ft_denoising_steps=int(train_cfg.ft_denoising_steps),mode="eval",run_dir=args.output)
    cfg,_ = config_for(first_args,"eval")
    OmegaConf.save(cfg,args.output/"evaluation-config.yaml")
    os.chdir(UPSTREAM)
    from env.gym_utils import make_async
    venv = make_async(cfg.env_name,num_envs=args.n_envs,wrappers=cfg.env.wrappers,
                      obs_dim=cfg.obs_dim,action_dim=cfg.action_dim,robomimic_env_cfg_path=cfg.robomimic_env_cfg_path)
    report = {"status":"running","started_utc":datetime.now(timezone.utc).isoformat(),
              "job_id":os.getenv("SLURM_JOB_ID"),"task":args.task,"arm":args.arm,
              "source_bundle":os.getenv("DPPO_SOURCE_BUNDLE"),
              "parameters":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},"checkpoints":{}}
    reference = None
    try:
        for iteration,checkpoint in zip(args.iterations,checkpoints):
            folder = args.output/f"iteration-{iteration}"
            folder.mkdir()
            cfg.model.network_path = str(checkpoint)
            model = hydra.utils.instantiate(cfg.model).eval()
            summary,initial = evaluate(venv,model,cfg,args,folder,reference)
            if reference is None:
                reference = initial
                np.save(args.output/"initial-observations.npy",initial)
            del model
            if args.branch_repeats:
                train_cfg.model.network_path = str(checkpoint)
                train_cfg.model.device = args.device
                if "diagnostics_path" in train_cfg.model:
                    train_cfg.model.diagnostics_path = None
                model = hydra.utils.instantiate(train_cfg.model).eval()
                summary["exploration"] = branch_probe(venv,model,cfg,args,folder)
                del model
            summary["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            summary["checkpoint"] = str(checkpoint)
            write_json(folder/"summary.json",summary)
            report["checkpoints"][str(iteration)] = summary
            write_json(args.output/"audit.json",report)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        venv.close()
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output/"audit.json",report)


if __name__ == "__main__":
    main()
