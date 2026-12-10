#!/usr/bin/env python3
"""Step 2: colour + registered depth -> MediaPipe 21 hand landmarks -> 3D in mm (camera frame).
Writes frames.jsonl and overlay PNGs to a run folder. Opens no windows.
Camera frame (ROS optical): x right, y DOWN, z forward (away from camera)."""
import argparse, json, os, sys, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
import message_filters
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder

# 21-landmark skeleton (MediaPipe order) for drawing
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def color_to_rgb(msg):
    h, w = msg.height, msg.width
    a = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
    if msg.encoding == "rgb8":
        return a
    if msg.encoding == "bgr8":
        return a[:, :, ::-1]
    raise ValueError(f"unexpected colour encoding {msg.encoding}")


def depth_to_mm(msg):
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError(f"unexpected depth encoding {msg.encoding}")
    dt = np.dtype(">u2" if msg.is_bigendian else "<u2")
    return np.frombuffer(msg.data, dt).reshape(msg.height, msg.step // 2)[:, :msg.width]


def depth_at(depth, u, v, r, zmin, zmax):
    """Median depth (mm) of a (2r+1)^2 window, ignoring zeros / out-of-range.
    Returns (z or None, number of valid pixels, IQR in mm or None)."""
    h, w = depth.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return None, 0, None
    win = depth[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1].astype(np.float32)
    vals = win[(win >= zmin) & (win <= zmax)]
    if vals.size < 3:
        return None, int(vals.size), None
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    return float(q50), int(vals.size), float(q75 - q25)


def backproject(u, v, z, K):
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    return [(u - cx) * z / fx, (v - cy) * z / fy, z]


def make_overlay(rgb, depth, hands, zmin, zmax):
    """Left: colour + landmarks (green = has depth, red = no depth).
    Right: colour blended with depth colour map (to check colour/depth alignment)."""
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    left = bgr.copy()
    for hd in hands:
        uv = hd["uv"]
        for a, b in EDGES:
            cv2.line(left, tuple(map(int, uv[a])), tuple(map(int, uv[b])), (255, 255, 255), 2)
        for (u, v), p in zip(uv, hd["xyz_mm"]):
            cv2.circle(left, (int(u), int(v)), 6, (0, 200, 0) if p is not None else (0, 0, 255), -1)
        cv2.putText(left, f'{hd["label"]} {hd["score"]:.2f}', (int(uv[0][0]) + 10, int(uv[0][1]) + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    d8 = np.clip((depth.astype(np.float32) - zmin) / (zmax - zmin) * 255, 0, 255).astype(np.uint8)
    cm = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
    cm[depth == 0] = 0
    right = cv2.addWeighted(bgr, 0.5, cm, 0.5, 0)
    for hd in hands:
        for u, v in hd["uv"]:
            cv2.circle(right, (int(u), int(v)), 4, (255, 255, 255), -1)
    small = lambda im: cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return np.hstack([small(left), small(right)])


class Hand3D(Node):
    def __init__(self, a):
        super().__init__("hand3d")
        self.a = a
        self.K = None
        self.run_dir = os.path.join(os.path.expanduser(a.out), time.strftime("run_%Y%m%d_%H%M%S"))
        os.makedirs(self.run_dir, exist_ok=True)
        self.jsonl = open(os.path.join(self.run_dir, "frames.jsonl"), "w")
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.expanduser(a.model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = -1
        self.n = 0
        self.saved = 0
        self.win_n, self.win_t0, self.proc_ms = 0, time.time(), 0.0

        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_info, qos_profile_sensor_data)
        cs = message_filters.Subscriber(self, Image, "/camera/color/image_raw", qos_profile=qos_profile_sensor_data)
        ds = message_filters.Subscriber(self, Image, "/camera/depth_registered/image_rect",
                                        qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], queue_size=10, slop=a.slop)
        self.sync.registerCallback(self.on_frame)
        self.get_logger().info(f"Writing to {self.run_dir}  (Ctrl+C to stop)")

    def on_info(self, msg):
        if self.K is None:
            self.get_logger().info(f"camera_info: fx={msg.k[0]:.2f} fy={msg.k[4]:.2f} cx={msg.k[2]:.2f} cy={msg.k[5]:.2f}")
        self.K = list(msg.k)

    def on_frame(self, cmsg, dmsg):
        if self.K is None:
            return
        t0 = time.time()
        rgb = color_to_rgb(cmsg)
        depth = depth_to_mm(dmsg)
        if depth.shape != rgb.shape[:2]:
            self.get_logger().error(f"depth {depth.shape} != colour {rgb.shape[:2]}: is depth_registration on?")
            return
        H, W = depth.shape
        stamp = cmsg.header.stamp.sec + cmsg.header.stamp.nanosec * 1e-9
        ts = int(stamp * 1000)
        ts = ts if ts > self.last_ts else self.last_ts + 1   # VIDEO mode needs increasing timestamps
        self.last_ts = ts
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts)

        hands = []
        for lms, hcat in zip(res.hand_landmarks, res.handedness):
            raw = hcat[0].category_name
            # MediaPipe assumes a mirrored (selfie) image; this camera is not mirrored -> swap by default
            label = {"Left": "Right", "Right": "Left"}.get(raw, raw) if self.a.flip else raw
            uv, xyz, npx, iqr = [], [], [], []
            for p in lms:
                u, v = p.x * W, p.y * H
                z, k, q = depth_at(depth, u, v, self.a.radius, self.a.zmin, self.a.zmax)
                uv.append([round(u, 1), round(v, 1)])
                xyz.append([round(c, 1) for c in backproject(u, v, z, self.K)] if z is not None else None)
                npx.append(k)
                iqr.append(None if q is None else round(q, 1))
            hands.append(dict(label=label, label_raw=raw, score=round(float(hcat[0].score), 3),
                              uv=uv, xyz_mm=xyz, n_px=npx, iqr_mm=iqr))

        self.jsonl.write(json.dumps(dict(stamp=round(stamp, 4), W=W, H=H, hands=hands)) + "\n")
        self.n += 1
        if self.n % self.a.save_every == 0 and self.saved < self.a.max_images:
            cv2.imwrite(os.path.join(self.run_dir, f"overlay_{self.n:05d}.png"),
                        make_overlay(rgb, depth, hands, self.a.zmin, self.a.zmax))
            self.saved += 1

        self.proc_ms += (time.time() - t0) * 1000
        self.win_n += 1
        if time.time() - self.win_t0 >= 1.0:
            fps = self.win_n / (time.time() - self.win_t0)
            s = " | ".join(f'{h["label"]}: {sum(p is not None for p in h["xyz_mm"])}/21 depth, '
                           f'wrist={h["xyz_mm"][0]}' for h in hands) or "no hand"
            self.get_logger().info(f"{fps:4.1f} fps, {self.proc_ms / self.win_n:5.1f} ms/frame | {s}")
            self.win_n, self.win_t0, self.proc_ms = 0, time.time(), 0.0

    def close(self):
        self.jsonl.close()
        self.lm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "hand_landmarker.task"))
    ap.add_argument("--out", default=os.path.join(ROOT, "recordings", "hand3d"))
    ap.add_argument("--radius", type=int, default=4, help="window half-size in pixels (4 -> 9x9)")
    ap.add_argument("--zmin", type=float, default=150.0, help="mm")
    ap.add_argument("--zmax", type=float, default=2000.0, help="mm")
    ap.add_argument("--slop", type=float, default=0.05, help="max colour/depth time gap, s")
    ap.add_argument("--save-every", type=int, default=15)
    ap.add_argument("--max-images", type=int, default=100)
    ap.add_argument("--no-flip", dest="flip", action="store_false", help="keep MediaPipe's raw Left/Right")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = Hand3D(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        print("Saved to", node.run_dir)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
