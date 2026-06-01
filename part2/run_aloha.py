#!/usr/bin/env python3
"""
Part II – VLA Model Integration
================================
Loads the pretrained LeRobot ACT policy for the ALOHA bimanual cube-transfer
task and runs it inside the gym-aloha MuJoCo simulator.

Architecture
------------
Policy  : Action Chunking Transformer (ACT) – lerobot/act_aloha_sim_transfer_cube_human
          83 % success rate over 500 sim episodes (LeRobot benchmark).
Robot   : Simulated ALOHA bimanual arms (2 × ViperX 6-DOF + 2 grippers = 14 DOF).
Task    : AlohaTransferCube-v0 – pick up a cube with the right arm and hand
          it to the left arm.
Sim     : gym-aloha wraps MuJoCo; render_mode="human" opens the MuJoCo viewer.

Observation format (what gym-aloha returns when obs_type="pixels_agent_pos")
  obs["pixels"]["top"]  – (480, 640, 3) uint8, overhead camera (only camera exposed)
  obs["agent_pos"]      – (14,) float64, current joint positions

Policy input format (LeRobot tensor batch, on device)
  "observation.images.top"  – (1, 3, 480, 640) float32 in [0, 1]
  "observation.state"       – (1, 14) float32

The ACT policy uses action chunking: it predicts a chunk of 100 future
joint-position targets and executes them one step at a time, only re-querying
the model when the queue is exhausted.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.cuda
import gymnasium as gym

# gym_aloha registers the env IDs; the import itself is the side effect we need.
import gym_aloha  # noqa: F401

# Support both the old and new LeRobot package layouts.
try:
    from lerobot.policies.act.modeling_act import ACTPolicy
except ImportError:
    from lerobot.common.policies.act.modeling_act import ACTPolicy


def _default_device() -> str:
    """Return 'cuda' only if the GPU is actually executable by this PyTorch build.

    The RTX 5090 is sm_120 (Blackwell). PyTorch ≤ 2.7.1+cu126 was compiled
    for up to sm_90, so even though torch.cuda.is_available() returns True,
    any kernel launch will fail with 'no kernel image available'. We detect this
    by checking the device compute capability against the max supported by the
    installed build.
    """
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(0)
    sm = major * 10 + minor
    # Parse the highest SM in the build (e.g. "sm_50 sm_60 ... sm_90" → 90)
    try:
        import re
        caps_str = torch.cuda.get_arch_list()  # e.g. ['sm_50', 'sm_60', ..., 'sm_90']
        max_sm = max(int(re.sub(r"[^0-9]", "", c)) for c in caps_str)
    except Exception:
        max_sm = 90  # safe fallback
    if sm > max_sm:
        print(
            f"Note: GPU sm_{sm} exceeds this PyTorch build's max sm_{max_sm}. "
            "Falling back to CPU. Install a PyTorch build with CUDA 12.8+ for GPU support."
        )
        return "cpu"
    return "cuda"


MODEL_ID = "lerobot/act_aloha_sim_transfer_cube_human"
ENV_ID = "gym_aloha/AlohaTransferCube-v0"

# gym_aloha/AlohaTransferCube-v0 exposes only the overhead "top" camera.
# The pretrained policy was also trained with only this view
# (config.image_features = {"observation.images.top": shape (3,480,640)}).
_IMAGE_KEY_MAP: dict[str, str] = {
    "top": "observation.images.top",
}


def preprocess_obs(obs: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Convert a gym-aloha observation dict to the LeRobot policy input format.

    Images are converted from (H, W, 3) uint8 to (1, 3, H, W) float32 in [0, 1].
    Joint positions are converted from (14,) float64 to (1, 14) float32.
    The policy's internal normalisation layers handle mean/std scaling.
    """
    batch: dict[str, torch.Tensor] = {}

    for gym_key, policy_key in _IMAGE_KEY_MAP.items():
        img: np.ndarray = obs["pixels"][gym_key]           # (H, W, 3) uint8
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        batch[policy_key] = t.unsqueeze(0).to(device)      # (1, 3, H, W)

    state: np.ndarray = obs["agent_pos"]                   # (14,) float64
    batch["observation.state"] = (
        torch.from_numpy(state).float().unsqueeze(0).to(device)  # (1, 14)
    )

    return batch


def run_episode(
    policy: ACTPolicy,
    env: gym.Env,
    device: torch.device,
    max_steps: int,
) -> dict:
    """Run one episode and return a summary dict."""
    policy.reset()
    obs, _ = env.reset()

    total_reward = 0.0
    success = False

    for step in range(max_steps):
        batch = preprocess_obs(obs, device)

        with torch.no_grad():
            action = policy.select_action(batch)  # (1, 14) or (14,)

        action_np = action.cpu().numpy().reshape(-1)
        obs, reward, terminated, truncated, info = env.step(action_np)

        total_reward += float(reward)

        if "is_success" in info and info["is_success"]:
            success = True

        if terminated or truncated:
            break

    return {"total_reward": total_reward, "steps": step + 1, "success": success}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a pretrained ACT policy on the ALOHA cube-transfer task."
    )
    p.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="HuggingFace repo ID of a pretrained LeRobot ACT policy.",
    )
    p.add_argument(
        "--n-episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes to run.",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=400,
        help="Maximum steps per episode. gym_aloha truncates at 300 internally.",
    )
    p.add_argument(
        "--device",
        default=_default_device(),
        help="Torch device.  Defaults to cuda if a compatible GPU is available, else cpu.",
    )
    p.add_argument(
        "--no-render",
        action="store_true",
        help="Disable the MuJoCo viewer (useful for headless benchmarking).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    render_mode = None if args.no_render else "human"

    print(f"Device      : {device}")
    print(f"Policy      : {args.model_id}")
    print(f"Environment : {ENV_ID}  (render_mode={render_mode})")
    print()

    print("Loading policy from HuggingFace Hub …")
    t0 = time.perf_counter()
    policy: ACTPolicy = ACTPolicy.from_pretrained(args.model_id)
    policy.to(device)
    policy.eval()
    print(f"Policy loaded in {time.perf_counter() - t0:.1f} s\n")

    env = gym.make(ENV_ID, obs_type="pixels_agent_pos", render_mode=render_mode)

    results = []
    for ep in range(args.n_episodes):
        result = run_episode(policy, env, device, args.max_steps)
        results.append(result)
        status = "SUCCESS" if result["success"] else "failure"
        print(
            f"  Episode {ep + 1:2d}/{args.n_episodes}  "
            f"reward={result['total_reward']:6.1f}  "
            f"steps={result['steps']:4d}  {status}"
        )

    env.close()

    n_success = sum(r["success"] for r in results)
    avg_reward = sum(r["total_reward"] for r in results) / len(results)
    print(
        f"\nResults over {args.n_episodes} episodes: "
        f"success_rate={n_success / args.n_episodes * 100:.1f}%  "
        f"avg_reward={avg_reward:.1f}"
    )


if __name__ == "__main__":
    main()
