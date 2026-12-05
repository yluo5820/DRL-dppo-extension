#!/usr/bin/env python3
"""Verify and summarize the completed v13 study against its fixed v11 controls."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/"checks/results/square-kl-budget-v13"
OUTPUT = ROOT/"checks/results/square-screen/kl-budget"
ARMS = ["correlated", "permuted"]
SAMPLERS = ["correlated", "permuted", "scaled"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def paired_interval(values, indices, mask=None):
    if mask is None:
        mask = np.ones(len(values), dtype=bool)
    counts = mask[indices].sum(1)
    assert counts.min() > 0
    draws = (values[indices]*mask[indices]).sum(1)/counts
    return {"mean":float(values[mask].mean()), "fixed_policy_reset_bootstrap_95":np.quantile(draws,[.025,.975]).tolist()}


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    raw = INPUT/"raw"
    meta = json.loads((INPUT/"completed-metadata.json").read_text())
    files = meta["files"]
    exported = json.loads((raw/"export-manifest.json").read_text())
    for item in exported:
        assert sha(raw/item["path"]) == item["sha256"]
    original = json.loads((ROOT/"checks/results/square-screen/replication-progress.json").read_text())
    mechanism = json.loads((ROOT/"checks/results/square-screen/mechanisms/analysis.json").read_text())
    original_hashes = {r["path"]:r["sha256"] for r in mechanism["source_artifacts"]}
    reference_raw = ROOT/"checks/results/square-crossover-v12/raw/log/preparation"
    reference = npz(reference_raw/"denoising-bank.npz")
    bc_means = npz(reference_raw/"denoising-means.npz")["bc"].reshape(-1,4,7)
    physical_bank = npz(reference_raw/"bank.npz")
    masks = {t:~(physical_bank["rewards"][:,:t//4] >= 4).any(1) for t in [80,200]}
    episode_indices = np.random.default_rng(20261205).integers(0,500,(10000,500))
    branch_indices = np.random.default_rng(20261206).integers(0,20,(10000,20))
    outcomes, continuation_values, runs = {}, {}, []
    for seed in range(3):
        for arm in ARMS:
            prefix = f"log/seed-{seed}-{arm}"
            receipt = files[prefix+"/receipt.json"]["data"]
            assert receipt["status"] == "passed" and all(s["status"] == "passed" for s in receipt["stages"])
            assert receipt["source_bundle_sha256"] == files["submission.json"]["data"]["source_bundle_sha256"]
            assert receipt["manifest_sha256"] == files["submission.json"]["data"]["manifest_sha256"]
            assert files[prefix+"/training/verification.json"]["data"]["status"] == "passed"
            assert files[prefix+"/training/kl-budget-verification.json"]["data"]["status"] == "passed"
            audit = files[prefix+"/paired-audit/audit.json"]["data"]
            assert audit["status"] == "passed"
            for cp in [10,20,30]:
                data = npz(raw/prefix/f"paired-audit/iteration-{cp}/episodes.npz")
                successes = data["rewards"] >= 4
                np.testing.assert_array_equal(successes.any(1),data["success"])
                np.testing.assert_array_equal(data["rewards"].sum(1),data["episode_return"])
                np.testing.assert_array_equal(np.where(successes.any(1),(successes.argmax(1)+1)*4,400),data["success_time_capped_steps"])
                assert len(data["seeds"]) == 500 and data["success"].sum() == audit["checkpoints"][str(cp)]["successful_episodes"]
                if cp == 30:
                    old_path = (f"checks/results/cluster/log/square-pilot-v11-s0/{arm}/paired-audit/iteration-30/episodes.npz" if seed == 0
                                else f"checks/results/cluster/square-mechanism-raw-v11/seed-{seed}/{arm}/iteration-30/episode-metrics.npz")
                    assert sha(ROOT/old_path) == original_hashes[old_path]
                    old = npz(ROOT/old_path)
                    for key in ["seeds","sample_batch_seed","sample_row"]:
                        np.testing.assert_array_equal(data[key],old[key])
                    np.testing.assert_allclose(data["initial"],old["initial"],rtol=0,atol=1e-6)
                    outcomes[(seed,arm,"budget")] = data
                    outcomes[(seed,arm,"original")] = old
            rows = files[prefix+"/training/kl-budget-diagnostics.jsonl"]["data"]
            assert [r["iteration"] for r in rows] == list(range(31))
            updates = [r for r in rows if r["actor_proposals"]]
            assert len(updates) == 26
            for r in updates:
                assert r["banks"]["control"]["own_kl"]["mean"] <= .05
                assert r["critic_minibatches"] == 200
                assert len(r["actor_proposals"])+r["actor_steps_skipped"] == 200
                assert all(e["accepted_own_kl_mean"] <= .05 for e in r["actor_proposals"])
                assert r["reference_bank_sha256"] == sha(reference_raw/"denoising-bank.npz")
            tail_path = raw/prefix/"training/kl-budget-arrays/iteration-29.npz"
            assert sha(tail_path) == rows[29]["arrays_sha256"]
            tail = npz(tail_path)
            np.testing.assert_array_equal(tail["shared_stages"],np.repeat(9-reference["denoising_times"],40))
            delta = ((tail["shared_new_mean"]-bc_means)/tail["shared_std"]).astype(float)
            cumulative = float((.5*delta**2).sum((-1,-2)).mean())
            series = json.loads((raw/prefix/"training/result.json").read_text())
            evaluations = [r for r in series if "eval_success_rate" in r]
            x = np.array([r["step"] for r in evaluations]); y = np.array([r["eval_success_rate"] for r in evaluations])
            assert x.tolist() == [0,720000,1440000,2160000]
            auc = float((np.diff(x)*(y[:-1]+y[1:])/2).sum()/2160000)
            proposals = [e for r in updates for e in r["actor_proposals"]]
            own = lambda bank,metric:float(np.mean([r["banks"][bank][metric]["mean"] for r in updates]))
            runs.append({"seed":seed,"arm":arm,"checkpoints":{k:{n:v[n] for n in ["success_rate","mean_episode_return","mean_success_time_capped_steps"]} for k,v in audit["checkpoints"].items()},
                         "normalized_success_auc":auc,"training_evaluations":evaluations,
                         "accepted_actor_proposals":sum(e["fraction"]>0 for e in proposals),
                         "actor_proposals":len(proposals),"skipped_actor_steps":sum(r["actor_steps_skipped"] for r in updates),
                         "budget_limited_rounds":sum(r["actor_proposals"][-1]["fraction"]<1 for r in updates),
                         "mean_control_kl":own("control","own_kl"),"mean_guard_holdout_kl":own("heldout","own_kl"),
                         "mean_shared_iid_update_drift":own("shared","iid_metric"),"final_bc_drift_common_iid":cumulative})
            common = files[prefix+"/common-continuations/receipt.json"]["data"]
            assert common["status"] == "passed" and common["continuations"] == 1920
            for cp in [10,30]:
                for sampler in SAMPLERS:
                    key = f"checkpoint-{cp}-{sampler}"
                    assert common["conditions"][key]["actor_sha256_unchanged"]
                    for t in [80,200]:
                        batches=[]
                        for repeat in range(8):
                            data = npz(raw/prefix/f"common-continuations/{key}/step-{t}-repeat-{repeat}.npz")
                            np.testing.assert_array_equal(data["seeds"],physical_bank["seeds"])
                            np.testing.assert_array_equal(data["prefix_success"],~masks[t])
                            assert (data["sample_seed"] == 940000+repeat).all()
                            assert data["rewards"].shape == (20,(400-t)//4)
                            np.testing.assert_array_equal(data["success"],(data["rewards"]>=4).any(1))
                            batches.append(data["success"].astype(float))
                        values=np.mean(batches,axis=0)
                        np.testing.assert_allclose(values[masks[t]].mean(),common["conditions"][key]["summary"][str(t)]["acquisition_success_rate"])
                        continuation_values[(seed,arm,cp,sampler,t)] = values
    comparisons = {}
    for metric in ["success","episode_return","success_time_capped_steps"]:
        mean = lambda a,regime:np.mean([outcomes[(s,a,regime)][metric].astype(float) for s in range(3)],axis=0)
        contrasts={"budget_permuted_minus_natural":mean("permuted","budget")-mean("correlated","budget"),
                   "original_permuted_minus_natural":mean("permuted","original")-mean("correlated","original")}
        contrasts.update({f"{a}_budget_minus_original":mean(a,"budget")-mean(a,"original") for a in ARMS})
        contrasts["change_in_permutation_advantage"]=contrasts["budget_permuted_minus_natural"]-contrasts["original_permuted_minus_natural"]
        comparisons[metric]={k:paired_interval(v,episode_indices) for k,v in contrasts.items()}
    summaries={}
    for arm in ARMS:
        chosen=[r for r in runs if r["arm"]==arm]
        summaries[arm]={"final_success":float(np.mean([r["checkpoints"]["30"]["success_rate"] for r in chosen])),
                        "original_final_success":original["arms"][arm]["mean_success_rate"],
                        "mean_return":float(np.mean([r["checkpoints"]["30"]["mean_episode_return"] for r in chosen])),
                        **{k:float(np.mean([r[k] for r in chosen])) for k in ["normalized_success_auc","accepted_actor_proposals","mean_control_kl","mean_guard_holdout_kl","mean_shared_iid_update_drift","final_bc_drift_common_iid"]}}
    sampler_effects={}
    for t in [80,200]:
        mean=lambda sampler:np.mean([continuation_values[(s,a,cp,sampler,t)] for s in range(3) for a in ARMS for cp in [10,30]],axis=0)
        sampler_effects[str(t)]={f"{a}_minus_{b}":paired_interval(mean(a)-mean(b),branch_indices,masks[t])
                                 for a,b in [("permuted","correlated"),("scaled","correlated"),("permuted","scaled")]}
    report={"status":"passed","observed_utc":meta["observed_utc"],"completed_eastern":"2026-12-05T08:11:01-05:00",
            "training_runs":6,"training_primitive_interactions":12960000,"continuations":11520,
            "source_bundle_sha256":files["submission.json"]["data"]["source_bundle_sha256"],
            "metadata_sha256":sha(INPUT/"completed-metadata.json"),"export_manifest_sha256":sha(raw/"export-manifest.json"),
            "reference_denoising_bank_sha256":sha(reference_raw/"denoising-bank.npz"),
            "reference_denoising_means_sha256":sha(reference_raw/"denoising-means.npz"),
            "v11_mechanism_analysis_sha256":sha(ROOT/"checks/results/square-screen/mechanisms/analysis.json"),
            "v11_replication_summary_sha256":sha(ROOT/"checks/results/square-screen/replication-progress.json"),
            "verification":"All receipts, actor updates, audit pairing and reward-derived outcomes checked; all 606 exports hash-verified. Final shared transition means checked against their diagnostic hashes. Full per-update Gaussian recomputation passed on cluster.",
            "uncertainty":"10,000 paired bootstrap draws jointly resample the same 500 evaluation resets or 20 reference trajectories across all frozen policies. These are conditional-on-trained-policy intervals, not uncertainty over new training seeds.",
            "runs":runs,"summaries":summaries,"paired_comparisons":comparisons,"frozen_sampler_effects":sampler_effects}
    (OUTPUT/"analysis.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    colors=["#2563eb","#c56d0b"]
    for j,arm in enumerate(ARMS):
        means=[summaries[arm]["original_final_success"],summaries[arm]["final_success"]]
        xpos=np.arange(2)+(j-.5)*.3
        axes[0].bar(xpos,np.array(means)*100,width=.28,color=colors[j],label="Natural" if j==0 else "Permuted",alpha=.75)
        for k,regime in enumerate(["original","budget"]):
            axes[0].scatter(np.full(3,xpos[k])+np.array([-.05,0,.05]),[outcomes[(s,arm,regime)]["success"].mean()*100 for s in range(3)],color=colors[j],edgecolors="white",zorder=3)
        axes[1].bar(j,summaries[arm]["accepted_actor_proposals"],color=colors[j],alpha=.75)
        axes[1].scatter(np.full(3,j)+np.array([-.05,0,.05]),[r["accepted_actor_proposals"] for r in runs if r["arm"]==arm],color=colors[j],edgecolors="white",zorder=3)
    axes[0].set(xticks=[0,1],xticklabels=["Uncapped v11","KL-budget v13"],ylabel="Final success (%)",ylim=(0,90),title="Lower success under the tested cap")
    axes[0].legend(frameon=False)
    axes[1].axhline(5200,color="#666",ls="--",label="Uncapped: 5,200")
    axes[1].set(xticks=[0,1],xticklabels=["Natural","Permuted"],ylabel="Accepted actor proposals",title="Fewer actor steps; critic work unchanged",ylim=(0,5700))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Square: three training seeds per method, 2.16M interactions each\nBars are means; points are individual seeds. Partial accepted steps count as proposals.",fontsize=11)
    fig.savefig(OUTPUT/"kl-budget.png",dpi=180);fig.savefig(OUTPUT/"kl-budget.pdf");plt.close(fig)
    print(json.dumps({"summaries":summaries,"success_comparisons":comparisons["success"],"frozen_sampler_effects":sampler_effects},indent=2))


if __name__ == "__main__":
    main()
