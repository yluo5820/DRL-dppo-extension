#!/usr/bin/env python3
"""Verify and summarize v12 frozen crossover; bootstrap shared reset trajectories.

All conditions, branch times, draws, and saved policies retain the same sampled
reset IDs in each bootstrap replicate. Intervals condition on the frozen actors
and reference-bank construction; they are not new-training-seed uncertainty.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "checks/results/square-crossover-v12"
OUTPUT = ROOT / "checks/results/square-screen/crossover"
SAMPLERS = ["correlated", "permuted", "scaled"]
TIMES = [80, 200]


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def estimate(values, mask, indices):
    """values has one paired contrast/average per reference reset trajectory."""
    count = mask[indices].sum(axis=1)
    assert (count > 0).all()
    samples = (values[indices]*mask[indices]).sum(axis=1)/count
    return {"mean": float(values[mask].mean()), "fixed_policy_reset_bootstrap_95": np.quantile(samples, [.025, .975]).tolist(),
            "eligible_reference_resets": int(mask.sum())}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = INPUT / "raw"
    meta = json.loads((INPUT/"completed-metadata.json").read_text())
    export = json.loads((raw/"export-manifest.json").read_text())
    for f in export:
        assert hashlib.sha256((raw/f["path"]).read_bytes()).hexdigest() == f["sha256"]
    files = meta["files"]
    manifest = files["manifest.json"]["data"]
    prep = files["log/preparation/receipt.json"]["data"]
    assert prep["status"] == "passed" and prep["replay_all_prefix_observations_and_rewards"] == "passed"
    bank = read_npz(raw/"log/preparation/bank.npz")
    assert hashlib.sha256((raw/"log/preparation/bank.npz").read_bytes()).hexdigest() == prep["bank_sha256"]
    masks = {t: ~(bank["rewards"][:, :t//4] >= 4).any(axis=1) for t in TIMES}
    indices = np.random.default_rng(20261205).integers(0, 20, (10000, 20))
    arrays, rows, weights = {}, [], manifest["weights"]
    continuations = 0
    for index, weight in enumerate(weights):
        receipt = files[f"log/weights/task-{index}/receipt.json"]["data"]
        assert receipt["status"] == "passed" and receipt["weight"] == weight
        for key in ["manifest_sha256", "source_bundle_sha256", "bank_sha256"]:
            assert receipt[key] == prep[key]
        assert receipt["actor_sha256"] == next(x["actor_sha256"] for x in prep["loading"] if x["weight"] == weight["label"])
        for sampler in SAMPLERS:
            condition = receipt["conditions"][sampler]
            assert condition["status"] == "passed" and condition["actor_sha256_unchanged"]
            for t in TIMES:
                data = []
                for repeat in range(8):
                    path = raw/f"log/weights/task-{index}/{sampler}/step-{t}-repeat-{repeat}.npz"
                    d = read_npz(path)
                    np.testing.assert_array_equal(d["seeds"], bank["seeds"])
                    np.testing.assert_array_equal(d["prefix_success"], ~masks[t])
                    assert (d["sample_seed"] == 940000+repeat).all() and (d["branch_step"] == t).all()
                    assert d["rewards"].shape == (20, (400-t)//4)
                    complete = d["rewards"] >= 4
                    success = complete.any(axis=1)
                    np.testing.assert_array_equal(d["success"], success)
                    np.testing.assert_allclose(d["episode_return"], d["rewards"].sum(axis=1), rtol=0, atol=0)
                    np.testing.assert_array_equal(d["success_time_capped_steps"], np.where(success, (complete.argmax(axis=1)+1)*4, 400-t))
                    data.append(d); continuations += 20
                metrics = {k: np.stack([d[k] for d in data]).astype(float) for k in ["success", "episode_return", "success_time_capped_steps", "final_chunk_success", "full_sequence_roughness"]}
                arrays[(index, sampler, t)] = metrics
                saved = condition["summary"][str(t)]
                np.testing.assert_allclose(metrics["success"][:, masks[t]].mean(), saved["acquisition_success_rate"])
                np.testing.assert_allclose(metrics["episode_return"][:, masks[t]].mean(), saved["acquisition_mean_return"])
                tracks = np.stack([d["eef_positions"] for d in data], axis=1)
                for offset, expected in saved["eef_variance_trace_m2_by_offset"].items():
                    np.testing.assert_allclose(tracks[:, :, int(offset)//4].var(axis=1, ddof=1).sum(-1).mean(), expected)
                rows.append({"weight": weight["label"], "sampler": sampler, "branch_step": t, **saved})
    assert continuations == 12480
    scopes = {"bc": [0], "all_learned": list(range(1, 13)),
              **{f"checkpoint_{cp}": [i for i,w in enumerate(weights) if w.get("iteration") == cp] for cp in [10,30]},
              **{f"{arm}_trained_checkpoint_{cp}": [i for i,w in enumerate(weights) if w.get("iteration") == cp and w.get("arm") == arm]
                 for arm in ["correlated", "permuted"] for cp in [10,30]}}
    contrasts = {}
    for scope, selected in scopes.items():
        by_time = {}
        for t in TIMES:
            condition_means = {sampler: {metric: np.stack([arrays[(i,sampler,t)][metric] for i in selected]).mean(axis=(0,1))
                                        for metric in ["success", "episode_return", "success_time_capped_steps"]} for sampler in SAMPLERS}
            differences = {}
            for a,b in [("permuted","correlated"),("scaled","correlated"),("permuted","scaled")]:
                differences[f"{a}_minus_{b}"] = {metric: estimate(condition_means[a][metric]-condition_means[b][metric], masks[t], indices)
                                                  for metric in condition_means[a]}
            by_time[str(t)] = {"conditions": {a:{k:float(v[masks[t]].mean()) for k,v in x.items()} for a,x in condition_means.items()}, "contrasts": differences}
        contrasts[scope] = by_time
    origins = {}
    for cp in [10,30]:
        for t in TIMES:
            per_seed = []
            for seed in range(3):
                i = next(i for i,w in enumerate(weights) if w.get("seed")==seed and w.get("iteration")==cp and w.get("arm")=="permuted")
                j = next(i for i,w in enumerate(weights) if w.get("seed")==seed and w.get("iteration")==cp and w.get("arm")=="correlated")
                delta = np.stack([arrays[(i,a,t)]["success"]-arrays[(j,a,t)]["success"] for a in SAMPLERS]).mean(axis=(0,1))
                per_seed.append(delta)
            origins[f"checkpoint_{cp}_step_{t}"] = {"per_seed_success_difference": [float(x[masks[t]].mean()) for x in per_seed],
                                                     **estimate(np.mean(per_seed,axis=0), masks[t], indices)}
    probe_bank = read_npz(raw/"log/preparation/denoising-bank.npz")
    means = read_npz(raw/"log/preparation/denoising-means.npz")
    probe_saved = files["log/preparation/denoising-summary.json"]["data"]
    drift = []
    for w in manifest["probe_weights"]:
        label = w["label"]
        if w["iteration"] == 0:
            np.testing.assert_array_equal(means[label],means["bc"])
            continue
        for reference in ["bc", f"{w['arm']}-s{w['seed']}-i{w['iteration']-10}"]:
            delta = ((means[label]-means[reference])/probe_bank["std"]).astype(float)
            value = .5*np.square(delta).sum(axis=(-1,-2))
            saved = next(r for r in probe_saved["contrasts"] if r["weight"]==label and r["reference"]==reference and r["metric"]=="iid")
            np.testing.assert_allclose(value.mean(),saved["overall"]["mean"],rtol=1e-12)
            groups = {}
            for j,t in enumerate(TIMES):
                v = value[:,j*20:(j+1)*20]
                groups[str(t)]={"all":float(v.mean()),"acquisition_states":float(v[:,masks[t]].mean()),
                                "maintenance_states":float(v[:,~masks[t]].mean()) if (~masks[t]).any() else None}
            drift.append({"weight":label,"arm":w["arm"],"seed":w["seed"],"iteration":w["iteration"],"reference":reference,
                          "mean":float(value.mean()),"median":float(np.median(value)),"p99":float(np.quantile(value,.99)),"by_branch_step":groups})
    final = {a:[r for r in drift if r["arm"]==a and r["iteration"]==30 and r["reference"]=="bc"] for a in ["correlated","permuted"]}
    drift_ratio = np.mean([r["mean"] for r in final["permuted"]])/np.mean([r["mean"] for r in final["correlated"]])
    report = {"observed_utc":meta["observed_utc"],"status":"passed","preparation_job":7553968,"array_job":7553969,
              "completed_eastern":"2026-12-04T21:04:38-05:00","conditions":39,"continuations":continuations,"reference_resets":20,
              "eligible_acquisition_resets":{str(t):int(mask.sum()) for t,mask in masks.items()},
              "uncertainty":"10,000 bootstrap draws resample the same 20 reference reset trajectories jointly across branches, noise repeats, samplers, and frozen weights. Intervals condition on these trained actors and reference-bank construction; not independent-training-seed uncertainty.",
              "source_bundle_sha256":prep["source_bundle_sha256"],"input_manifest_sha256":prep["manifest_sha256"],"bank_sha256":prep["bank_sha256"],
              "raw_export_manifest_sha256":hashlib.sha256((raw/"export-manifest.json").read_bytes()).hexdigest(),
              "rows":rows,"sampler_effects":contrasts,"trained_weight_origin_effects":origins,"common_iid_metric_drift":drift,
              "mean_final_drift_ratio_permuted_over_correlated":float(drift_ratio)}
    (OUTPUT/"analysis.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME",str(ROOT/".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for j,(pair,color,label) in enumerate([("permuted_minus_correlated","#c56d0b","Permuted − natural"),("scaled_minus_correlated","#07966a","Stronger iid − natural")]):
        estimates=[contrasts["all_learned"][str(t)]["contrasts"][pair]["success"] for t in TIMES]
        values=np.array([e["mean"] for e in estimates])*100
        bounds=np.array([e["fixed_policy_reset_bootstrap_95"] for e in estimates])*100
        axs[0].errorbar(np.arange(2)+(j-.5)*.1,values,yerr=np.stack([values-bounds[:,0],bounds[:,1]-values]),fmt="o",capsize=4,color=color,label=label)
    axs[0].axhline(0,color="#888",lw=.8)
    axs[0].set(xticks=[0,1],xticklabels=["Step 80\n20 eligible resets","Step 200\n15 eligible resets"],ylabel="Acquisition-success difference (pp)",title="Small sampler effects at fixed weights")
    axs[0].legend(frameon=False,fontsize=9)
    for j,(a,color) in enumerate([("correlated","#2563eb"),("permuted","#c56d0b")]):
        vals=[next(r["mean"] for r in final[a] if r["seed"]==s) for s in range(3)]
        axs[1].bar(np.arange(3)+(j-.5)*.3,vals,width=.3,color=color,label=a.title()+"-trained")
    axs[1].set(xticks=range(3),xticklabels=["Seed 0","Seed 1","Seed 2"],ylabel="Standardized transition-mean drift",title="Final checkpoints versus BC, common iid metric")
    axs[1].legend(frameon=False,fontsize=9)
    fig.suptitle("Frozen covariance crossover — shared states and weights\nLeft intervals resample reference resets; right values are checkpoint drift, not per-update KL",fontsize=11)
    fig.savefig(OUTPUT/"crossover.png",dpi=180);fig.savefig(OUTPUT/"crossover.pdf");plt.close(fig)
    print(json.dumps({"sampler_effects_all_learned":contrasts["all_learned"],"origins":origins,"final_drift_ratio":float(drift_ratio)},indent=2))


if __name__ == "__main__":
    main()
