#!/usr/bin/env python3
"""Live preview for placing the camera. Sends raw frames to stdout -> pipe into mpv --vo=x11.
Left: colour + MediaPipe landmarks (green = has depth, red = none). Right: colour/depth blend.
Top text: fps, wrist distance, and whether the whole hand is inside the image. Saves nothing."""
import os, sys, time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
import message_filters
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand3d_node import color_to_rgb, depth_to_mm, depth_at, backproject, make_overlay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder

MODEL = os.path.expanduser(os.path.join(ROOT, "models", "hand_landmarker.task"))
ZMIN, ZMAX, RADIUS = 150.0, 2000.0, 4
GOOD = (500, 700)  # mm, target wrist distance


class Live(Node):
    def __init__(self):
        super().__init__("hand_live_view")
        self.K = None
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.last_ts, self.t_prev, self.fps = -1, time.time(), 0.0
        self.out = sys.stdout.buffer
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_info, qos_profile_sensor_data)
        cs = message_filters.Subscriber(self, Image, "/camera/color/image_raw", qos_profile=qos_profile_sensor_data)
        ds = message_filters.Subscriber(self, Image, "/camera/depth_registered/image_rect",
                                        qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], queue_size=5, slop=0.05)
        self.sync.registerCallback(self.on_frame)

    def on_info(self, msg):
        self.K = list(msg.k)

    def on_frame(self, cmsg, dmsg):
        if self.K is None:
            return
        rgb, depth = color_to_rgb(cmsg), depth_to_mm(dmsg)
        if depth.shape != rgb.shape[:2] or rgb.shape[:2] != (720, 1280):
            return
        H, W = depth.shape
        ts = int((cmsg.header.stamp.sec + cmsg.header.stamp.nanosec * 1e-9) * 1000)
        ts = ts if ts > self.last_ts else self.last_ts + 1
        self.last_ts = ts
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts)

        hands, lines = [], []
        for lms, hcat in zip(res.hand_landmarks, res.handedness):
            uv, xyz = [], []
            for p in lms:
                u, v = p.x * W, p.y * H
                z = depth_at(depth, u, v, RADIUS, ZMIN, ZMAX)[0]
                uv.append([u, v])
                xyz.append(backproject(u, v, z, self.K) if z is not None else None)
            hands.append(dict(label=hcat[0].category_name, score=hcat[0].score, uv=uv, xyz_mm=xyz))
            inside = sum(0 <= u < W and 0 <= v < H for u, v in uv)
            zw = xyz[0][2] if xyz[0] else None
            lines.append(f"MP:{hcat[0].category_name}  wrist z={'--' if zw is None else f'{zw/10:.0f} cm'}  "
                         f"in image {inside}/21  depth {sum(p is not None for p in xyz)}/21")

        img = make_overlay(rgb, depth, hands, ZMIN, ZMAX)  # 1280 x 360, BGR
        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.t_prev, 1e-3)
        self.t_prev = now
        cv2.putText(img, f"{self.fps:4.1f} fps   target wrist distance {GOOD[0]//10}-{GOOD[1]//10} cm",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for i, s in enumerate(lines or ["no hand"]):
            cv2.putText(img, s, (10, 55 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        try:
            self.out.write(img.tobytes())
            self.out.flush()
        except BrokenPipeError:  # mpv window closed
            raise SystemExit(0)


def main():
    rclpy.init()
    node = Live()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.lm.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
