import argparse
import json
import sys
import jax
import torch
import train

if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--reward-component", choices=["box_target", "robot_target_qpos", "no_floor_collision"])
    p.add_argument("--reward-weight", type=float)
    opts, args = p.parse_known_args()
    if (opts.reward_component is None) != (opts.reward_weight is None):
        p.error("reward component and weight must both be provided")
    gpu = jax.devices("cuda")
    assert gpu and torch.cuda.is_available(), "CUDA unavailable"
    print("JAX", jax.__version__, gpu)
    print("PyTorch", torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory)
    if opts.reward_component is not None:
        original = train.registry.get_default_config
        def get_default_config(name):
            cfg = original(name)
            with cfg.unlocked():
                settings = cfg.reward_config.scales
                old = settings[opts.reward_component]
                settings[opts.reward_component] = opts.reward_weight
            print("REWARD_CHANGE", json.dumps({"component": opts.reward_component, "baseline": old, "variant": opts.reward_weight}))
            return cfg
        train.registry.get_default_config = get_default_config
    sys.argv[1:] = args
    train.main()