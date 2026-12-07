"""Evaluate a trained PandaPickCube policy against the unmodified task."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import jax
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import inference as sim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    ckpt = args.checkpoint
    folder = ckpt.parent
    output = args.output_dir or folder
    output.mkdir(parents=True, exist_ok=True)
    suffix = f"evaluation_seed{args.start_seed}_{args.start_seed+args.episodes-1}"
    runner = sim.build_runner(str(ckpt), "cpu")
    policy = runner.get_inference_policy(device="cpu")
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    sim.apply_mjx_overrides_to_playground_cfg(cfg)
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    dict_obs = isinstance(env.observation_size, dict)

    rows = []
    for seed in range(args.start_seed, args.start_seed + args.episodes):
        torch.manual_seed(seed)
        _, reward, grasp, success, distance = sim.rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
            dict_obs, reset, step
        )
        rows.append(dict(seed=seed, reward=float(reward), grasp=int(grasp),
                         success=int(success), distance_m=float(distance)))
    with (output / (suffix+".csv")).open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    scalars = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    samples = scalars.Scalars("Train/mean_reward") if "Train/mean_reward" in scalars.Tags()["scalars"] else []
    summary = dict(run=folder.name, checkpoint=ckpt.name, episodes=len(rows),
                   successes=sum(r["success"] for r in rows),
                   grasps=sum(r["grasp"] for r in rows),
                   success_rate=sum(r["success"] for r in rows) / len(rows),
                   eval_mean_return=float(np.mean([r["reward"] for r in rows])),
                   final_training_mean_reward=(float(samples[-1].value) if samples else None),
                   final_training_step=(int(samples[-1].step) if samples else None))
    (output / (suffix+".json")).write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
