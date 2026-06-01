# Part I — Safety Backend

A ROS2 safety backend node that detects humans using the robot's head RGBD camera and outputs safety decisions to prevent human injury.

---

## Quick Start

```bash
docker compose build
docker compose up
```

Requires the robot to be connected via Ethernet (`10.42.1.101` reachable) and `~/.cache/agibot` present on the host.

---

## ROS2 Topics

| Topic | Type | Rate | Description |
|---|---|---|---|
| `/safety/state` | `std_msgs/String` | 30 Hz | `STOP`, `SLOWDOWN`, or `CLEAR` |
| `/safety/velocity_factor` | `std_msgs/Float32` | 30 Hz | `0.0` – `1.0` velocity scale factor |
| `/safety/head_color` | `sensor_msgs/Image` | 30 Hz | Live BGR feed from head color camera |

### Safety States

| State | Condition | velocity_factor |
|---|---|---|
| `STOP` | Human ≤ 2.0 m | 0.0 |
| `SLOWDOWN` | Human 2.0 – 4.0 m | linear 0.0 → 1.0 |
| `CLEAR` | Human > 4.0 m or no detection | 1.0 |

Distance is measured as 3D Euclidean distance from `base_link` to the nearest edge of a fixed 3D bounding box (0.6 m × 0.6 m × 1.8 m) centred on the detected person.

---

## Health / Readiness

There is no dedicated HTTP health endpoint. The node signals readiness via ROS2 log on startup:

```
[INFO] [safety_backend]: SafetyCore ready — starting 30 Hz loop
```

Monitor liveness by checking topic publish rate:

```bash
ros2 topic hz /safety/state   # expect ~30 Hz
```

---

## Sensor Dropout Behaviour

If either the head color or head depth frame is unavailable (timeout or missing), the node immediately publishes:

```
state: STOP
velocity_factor: 0.0
```

This is a fail-safe — sensor loss is treated as an unknown environment, which defaults to STOP. The node continues attempting to retrieve frames on every subsequent tick and recovers automatically when frames return.

---

## Architecture Note

### Sensor Selection

**Head color camera** (`kHeadColor`, 1280×720 @ 30 fps) + **Head depth camera** (`kHeadDepth`, 1280×720 @ 30 fps), both on `head_link3`.

**Why:**
- Same frame, same resolution — depth pixels align with color pixels
- Depth gives accurate per-pixel distance for 3D localisation
- YOLOv8 on the color image gives robust person detection at 30 fps on CPU

### Human Detection Pipeline

1. YOLOv8-nano detects persons in the color frame (2D bounding boxes)
2. Full bounding box ROI is extracted from the depth image
3. Median of all valid depth values in the ROI gives a robust depth estimate
4. Bbox center + median depth is back-projected to 3D using depth camera intrinsics
5. Two-step TF chain: camera optical frame → `head_link3` (static extrinsic `kHeadRGBDToHeadLink3`) → `base_link` (dynamic, refreshed per frame)
6. Distance from `base_link` to nearest edge of fixed 3D bounding box around the person

### Coverage

| Zone | Covered? | How |
|---|---|---|
| Front | ✅ | Head color + depth |
| Sides | ❌ | Blind spot |
| Back | ❌ | Blind spot |

### Blind Spots

The side and back of the robot are not covered in this baseline. A person approaching from behind or the sides will not be detected until they enter the head camera's forward FOV: Horizontal FOV: 92.8° , Vertical FOV:   66.6°.

**Planned upgrade:** Fisheye cameras (left/right/back) combined with LiDAR point cloud projection for 360° coverage — fisheye provides 2D person detection, LiDAR provides 3D localisation for detections outside the depth camera's FOV.

### Fail-Safe Behaviour

| Failure | Behaviour |
|---|---|
| Color or depth frame timeout | Immediate STOP, recover when frames return |
| TF unavailable | Falls back to raw camera-frame distance (no base_link transform) |
| No person detected | CLEAR — `velocity_factor = 1.0` |
| GDK init failure | Process exits with error — container restarts via `restart: unless-stopped` |

---

## Running Without ROS2 (GDK-first baseline)

The core logic is in `safety_core.py` and runs standalone:

```bash
python3 safety_core.py
```

Output:
```
[CLEAR   ]  vf=1.00  dist=no human  9 ms
[SLOWDOWN]  vf=0.55  dist=3.10 m   10 ms
[STOP    ]  vf=0.00  dist=1.73 m   10 ms
```
