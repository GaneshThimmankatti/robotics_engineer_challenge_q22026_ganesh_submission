import time
import math
import numpy as np
import cv2
from ultralytics import YOLO


STOP_DIST = 2.0      # (in meters) hard stop
SLOWDOWN_DIST = 4.0  # (in meters) begin slowdown

# Fixed 3-D bounding box placed around each detected person (metres).
PERSON_HW = 0.30   # half width  (0.6 m total)
PERSON_HD = 0.30   # half depth  (0.6 m total)
PERSON_HH = 0.90   # half height (1.8 m total)


class SafetyCore:
    def __init__(self, model_path='yolov8n.pt'):
        # Warm up YOLO (forces fuse()) before DDS starts
        self.model = YOLO(model_path)
        self.model(np.zeros((640, 480, 3), dtype=np.uint8), classes=[0], verbose=False)

        # Import and init GDK after YOLO is fully loaded
        import agibot_gdk
        self._gdk = agibot_gdk
        assert agibot_gdk.gdk_init() == agibot_gdk.GDKRes.kSuccess, "gdk_init failed"

        self.cam = agibot_gdk.Camera()
        self.tf = agibot_gdk.TF()
        time.sleep(3)  # camera DDS needs 3 s; TF needs 2 s — 3 s covers both

        # Depth intrinsics for back-projection (head depth camera)
        intr = self.cam.get_camera_intrinsic(agibot_gdk.CameraType.kHeadDepth)
        self.fx, self.fy, self.cx, self.cy = intr.intrinsic

        # Static extrinsic: RGBD camera frame → head_link3
        # (camera optical axes ≠ URDF link axes — this rotation is significant)
        self._cam_to_head = self.tf.get_tf_from_sensor(
            agibot_gdk.SensorExtrinsicType.kHeadRGBDToHeadLink3
        )

    def _get_head_to_base_transform(self):
        """Look up the current head_link3 → base_link transform from GDK TF.
        Returns the transform object, or None if unavailable.
        The head can move (tilt/pan), so this is refreshed every frame.
        """
        for ts in self.tf.get_all_tf_from_base_link():
            if ts.child_frame_id == 'head_link3':
                return ts.transform
        return None

    def _depth_to_meters(self, depth_img):
        """Return a float32 (H, W) array in metres.
        GDK may return 16UC1 (uint16, mm) or 32FC1 (float32, m) as a flat buffer.
        """
        enc = getattr(depth_img, 'encoding', '')
        h, w = depth_img.height, depth_img.width
        flat = depth_img.data.flatten()

        if enc == '16UC1' or flat.dtype == np.uint16 or flat.size == h * w * 2:
            arr = flat.view(np.uint16).astype(np.float32).reshape(h, w) / 1000.0
        elif enc == '32FC1' or flat.size == h * w * 4:
            arr = flat.view(np.float32).reshape(h, w)
        else:
            # Best-effort: assume values are already one-per-pixel
            arr = flat.astype(np.float32).reshape(h, w)
            if arr.max() > 100.0:  # likely mm
                arr /= 1000.0
        return arr

    @staticmethod
    def _apply_transform(t, q, p):
        """Apply a rigid transform (translation t, quaternion q) to point p."""
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx**2 + qy**2)],
        ])
        r = R @ p
        return np.array([r[0] + t.x, r[1] + t.y, r[2] + t.z])

    def _pixel_to_base_link(self, u, v, depth_m, head_to_base):
        """Back-project pixel (u, v) + depth into base_link 3-D coordinates.

        Two-step chain:
          1. camera optical frame → head_link3  (static extrinsic kHeadRGBDToHeadLink3)
          2. head_link3          → base_link    (dynamic, refreshed per frame)
        """
        # Step 0: back-project to camera optical frame
        p_cam = np.array([
            (u - self.cx) * depth_m / self.fx,
            (v - self.cy) * depth_m / self.fy,
            depth_m,
        ])

        # Step 1: camera → head_link3
        c2h = self._cam_to_head
        p_head = self._apply_transform(c2h.translation, c2h.rotation, p_cam)

        # Step 2: head_link3 → base_link
        p_base = self._apply_transform(head_to_base.translation, head_to_base.rotation, p_head)
        return float(p_base[0]), float(p_base[1]), float(p_base[2])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_safety(self):
        """Grab one frame pair, detect humans, compute the safety decision.

        Returns a dict:
            state          : 'STOP' | 'SLOWDOWN' | 'CLEAR'
            velocity_factor: 0.0 – 1.0
            dist           : float (metres to nearest human) or None
            frame          : numpy.ndarray (BGR color image) or None
            reason         : str (only present on sensor dropout)
        """
        gdk = self._gdk
        color = self.cam.get_latest_image(gdk.CameraType.kHeadColor, 1000.0)
        depth = self.cam.get_latest_image(gdk.CameraType.kHeadDepth, 1000.0)

        if color is None or depth is None:
            return {
                'state': 'STOP',
                'velocity_factor': 0.0,
                'dist': None,
                'frame': None,
                'reason': 'sensor_dropout',
            }

        transform = self._get_head_to_base_transform()
        depth_m = self._depth_to_meters(depth)

        # GDK returns color frames as JPEG — decode to (H, W, 3) BGR
        frame = cv2.imdecode(color.data.flatten().view(np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            frame = color.data.reshape(color.height, color.width, -1)  # fallback: raw
        results = self.model(frame, classes=[0], verbose=False)  # class 0 = person

        min_dist = float('inf')
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                u = int((x1 + x2) / 2)
                v = int((y1 + y2) / 2)

                # Full bbox ROI — median over all valid depth pixels
                u1 = int(max(x1, 0));  u2 = int(min(x2, depth_m.shape[1]))
                v1 = int(max(y1, 0));  v2 = int(min(y2, depth_m.shape[0]))
                roi = depth_m[v1:v2, u1:u2]
                valid = roi[(roi > 0.1) & np.isfinite(roi)]
                if valid.size == 0:
                    continue
                d = float(np.median(valid))

                if transform is not None:
                    xb, yb, zb = self._pixel_to_base_link(u, v, d, transform)
                else:
                    xb, yb, zb = (u - self.cx) * d / self.fx, (v - self.cy) * d / self.fy, d

                # Distance from base_link origin to nearest point on the
                # fixed 3-D bounding box centred at the detected position.
                dx = max(0.0, abs(xb) - PERSON_HW)
                dy = max(0.0, abs(yb) - PERSON_HD)
                dz = max(0.0, abs(zb) - PERSON_HH)
                dist = math.sqrt(dx**2 + dy**2 + dz**2)
                if dist < min_dist:
                    min_dist = dist

        # Safety logic
        if min_dist <= STOP_DIST:
            state, vf = 'STOP', 0.0
        elif min_dist <= SLOWDOWN_DIST:
            state = 'SLOWDOWN'
            vf = (min_dist - STOP_DIST) / (SLOWDOWN_DIST - STOP_DIST)
        else:
            state, vf = 'CLEAR', 1.0

        return {
            'state': state,
            'velocity_factor': round(vf, 3),
            'dist': round(min_dist, 3) if min_dist != float('inf') else None,
            'frame': frame,
        }

    def close(self):
        self.cam.close_camera()
        self._gdk.gdk_release()


if __name__ == '__main__':
    core = SafetyCore()
    try:
        while True:
            t0 = time.time()
            d = core.compute_safety()
            elapsed = time.time() - t0
            dist_str = f"{d['dist']:.2f} m" if d['dist'] is not None else "no human"
            reason = f"  ({d['reason']})" if 'reason' in d else ''
            print(f"[{d['state']:8s}]  vf={d['velocity_factor']:.2f}  dist={dist_str}{reason}  {elapsed*1000:.0f} ms")
            time.sleep(max(0.0, 1 / 30 - elapsed))
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        core.close()
