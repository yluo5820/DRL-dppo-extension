"""Episode metrics with explicit success censoring and no reset-boundary jumps."""
import numpy as np


def episode_metrics(rewards, actions, act_steps, threshold=1.):
    rewards, actions = np.asarray(rewards), np.asarray(actions)
    if rewards.ndim != 2 or actions.ndim != 4 or actions.shape[:2] != rewards.shape:
        raise ValueError("Expected rewards [episode,chunk] and actions [episode,chunk,H,D]")
    if actions.shape[2] != act_steps or not np.isfinite(rewards).all() or not np.isfinite(actions).all():
        raise ValueError("Invalid action horizon or nonfinite rollout")
    complete = rewards / act_steps >= threshold
    success = complete.any(axis=1)
    first = np.where(success, complete.argmax(axis=1), -1)
    indices = np.arange(rewards.shape[1])[None, :]
    after_first = success[:, None] & (indices > first[:, None])
    lost = (after_first & ~complete).any(axis=1)
    loss_events = complete[:, :-1] & ~complete[:, 1:]
    time_upper = np.where(success, (first+1)*act_steps, rewards.shape[1]*act_steps)
    flat = actions.reshape(actions.shape[0], -1, actions.shape[-1])
    return {
        "success": success, "episode_return": rewards.sum(axis=1),
        "first_success_chunk": first, "success_time_capped_steps": time_upper,
        "success_lost_after_first": lost, "success_loss_events": loss_events.sum(axis=1),
        "final_chunk_success": complete[:, -1],
        "last_five_chunks_success": complete[:, -min(5,complete.shape[1]):].all(axis=1),
        "within_chunk_roughness": np.square(np.diff(actions,axis=2)).mean(axis=(1,2,3)),
        "boundary_roughness": np.square(actions[:,1:,0]-actions[:,:-1,-1]).mean(axis=(1,2)),
        "full_sequence_roughness": np.square(np.diff(flat,axis=1)).mean(axis=(1,2)),
        "action_outside_unit_fraction": (np.abs(actions)>1).mean(axis=(1,2,3)),
    }


def summarize_episodes(metrics):
    success = metrics["success"]
    return {"episodes": int(len(success)), "successful_episodes": int(success.sum()),
            "success_rate": float(success.mean()),
            "mean_episode_return": float(metrics["episode_return"].mean()),
            "mean_success_time_capped_steps": float(metrics["success_time_capped_steps"].mean()),
            "median_first_success_upper_step_given_success": float(np.median(metrics["success_time_capped_steps"][success])) if success.any() else None,
            "fraction_losing_success_given_success": float(metrics["success_lost_after_first"][success].mean()) if success.any() else None,
            "final_chunk_success_rate": float(metrics["final_chunk_success"].mean()),
            "last_five_chunks_success_rate": float(metrics["last_five_chunks_success"].mean()),
            **{f"mean_{key}":float(metrics[key].mean()) for key in ["within_chunk_roughness","boundary_roughness","full_sequence_roughness","action_outside_unit_fraction"]}}
