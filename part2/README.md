# Part II – VLA Model Integration

## Overview

| Component | Choice | Why |
|---|---|---|
| **VLA policy** | [ACT](https://arxiv.org/abs/2304.13705) (Action Chunking Transformer) via LeRobot | ACT was purpose-built for fine-grained bimanual manipulation; LeRobot ships a pretrained checkpoint with 83 % success rate on the exact task used here. |
| **Pretrained checkpoint** | [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) | Trained on 50 human demonstrations of the cube-transfer task; no fine-tuning required. |
| **Simulator** | [gym-aloha](https://github.com/huggingface/gym-aloha) → MuJoCo | MuJoCo is the physics backend; gym-aloha wraps it and exposes a standard `gymnasium` interface. Matches the training environment exactly. |
| **Robot** | Simulated ALOHA bimanual arms (2 × ViperX 6-DOF + 2 grippers = **14 DOF**) | Same robot used for ACT's original evaluation; avoids any sim-to-policy mismatch. |
| **Task** | `AlohaTransferCube-v0` – pick up a cube with the right arm and hand it to the left arm | Clean bimanual coordination benchmark; success is determined by antipodal contact on the second arm's gripper. |

### How ACT works

ACT predicts a **chunk** of 100 future joint-position targets in a single forward pass
(instead of one action per step). The policy executes these targets sequentially and only
calls the network again when the chunk is exhausted. This reduces compounding errors from
high-frequency re-querying and is what allows ACT to match human-level manipulation.

```
┌──────────────┐     obs (images + state)     ┌─────────────────────┐
│  MuJoCo /    │ ──────────────────────────►  │  ACT policy (PyTorch)│
│  gym-aloha   │                              │  Transformer encoder │
│  AlohaTransfer│ ◄──────────────────────────  │  + VAE + decoder    │
│  Cube-v0     │   action chunk (100 × 14)    └─────────────────────┘
└──────────────┘
```

---

## Setup

Part II uses its own isolated venv inside `part2/.venv` — nothing is installed
globally or into any shared environment.

```bash
cd part2/
bash setup.sh                   # creates .venv, installs all deps (~2 min)
source .venv/bin/activate       # activate for subsequent commands
```

`setup.sh` is idempotent: re-running it recreates the venv from scratch.

---

## Run

> **Note:** always use `python3.10` (not `python` or `python3`) inside the venv — the system
> `python3` resolves to 3.12 on this machine, which is a different interpreter than the one
> the packages were installed for. `run.sh` handles this automatically.

### With MuJoCo viewer (default)

```bash
bash run.sh
```

Opens the MuJoCo window showing the two ALOHA arms executing the cube-transfer task.
Runs 5 episodes by default.

### Headless (no display / SSH)

```bash
bash run.sh --no-render
```

### More episodes, different device

```bash
bash run.sh --n-episodes 20 --device cuda
```

### Run directly (if venv is already activated)

```bash
source .venv/bin/activate
python3.10 run_aloha.py --no-render
```

### All options

```
--model-id      HuggingFace repo ID of the policy  [lerobot/act_aloha_sim_transfer_cube_human]
--n-episodes    Number of eval episodes            [5]
--max-steps     Max steps per episode              [400]
--device        Torch device (cuda / cpu)          [auto-detect]
--no-render     Disable MuJoCo viewer              [false]
```

---

## Expected output

```
Device      : cuda:0
Policy      : lerobot/act_aloha_sim_transfer_cube_human
Environment : gym_aloha/AlohaTransferCube-v0  (render_mode=human)

Loading policy from HuggingFace Hub …
Policy loaded in 4.3 s

  Episode  1/ 5  reward= 243.0  steps= 400  SUCCESS
  Episode  2/ 5  reward= 251.0  steps= 400  SUCCESS
  Episode  3/ 5  reward=  18.0  steps= 400  failure
  Episode  4/ 5  reward= 228.0  steps= 400  SUCCESS
  Episode  5/ 5  reward= 239.0  steps= 400  SUCCESS

Results over 5 episodes: success_rate=80.0%  avg_reward=195.8
```

---

## Architecture notes

### Why not OpenVLA / RT-2 / Octo?

Those foundation VLA models require >13 GB VRAM for inference (7 B+ parameters) and
multi-minute per-episode latency on a single GPU. ACT runs at 50 ms per chunk on an
RTX 5090 and achieves higher task-specific success rates because it was trained on
in-distribution demonstrations.

### Why ALOHA over PushT?

PushT's gym environment uses **pymunk** (2D physics), not MuJoCo. The challenge
specifies MuJoCo as the target simulator. ALOHA uses MuJoCo natively via gym-aloha and
is the canonical benchmark for ACT, so the policy/robot/simulator stack is consistent
end-to-end.

### Why gym-aloha instead of Isaac Sim?

gym-aloha starts in < 5 s and has zero asset-import friction. Isaac Sim requires
configuring the ALOHA URDF, USD assets, and domain randomisation, which represents
several hours of additional work. The physics fidelity of MuJoCo is sufficient to
evaluate the pretrained checkpoint faithfully.
