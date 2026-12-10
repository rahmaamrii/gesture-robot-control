#!/usr/bin/env python3
"""Real-time gesture classification from the Kinova Vision camera.
colour + registered depth -> MediaPipe -> 3D (camera) -> virtual head-mounted Leap (VR-GD frame)
-> sliding window (last --win s, resampled to T=40) -> PI-ST-GNN -> live window (raw frames to stdout -> mpv).

Default --mode segment: waits until the hands move, collects the WHOLE movement, and classifies it once
the hands are still again (like the recorded tests: hold - gesture - hold). --mode sliding: old behaviour.
Same conversion as to_vrgd.py --setup facing --look-at-hands --hand-dist --track-hands.
The model has no "no gesture" class: it always outputs some gesture, so read the confidence.
"""
import argparse, math, os, sys, time
from collections import deque
import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String, Bool
import message_filters
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hand3d_node import color_to_rgb, depth_to_mm, depth_at, backproject, EDGES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
MP_START = {"Thumb": [1, 1, 2, 3], "Index": [None, 5, 6, 7], "Middle": [None, 9, 10, 11],
            "Ring": [None, 13, 14, 15], "Pinky": [None, 17, 18, 19]}
META_T = {"Index": 0.34, "Middle": 0.30, "Ring": 0.35, "Pinky": 0.37}
DESC = {"G11": "thumb-pinky", "G39": "swipe right", "G40": "swipe left", "G41": "scroll up", "G42": "scroll down",
        "G45": "grab", "G46": "throw", "G15": "check mark", "G16": "X", "G17": "double click", "G18": "hold", "G37": ""}
T = 40


def to_level(p, a):
    """camera point (mm) -> head frame with level axes: x = user's left, y = forward, z = down (facing setup)."""
    x, y, z = p
    t = math.radians(a.tilt)
    fwd = z * math.cos(t) - y * math.sin(t)
    down = y * math.cos(t) + z * math.sin(t)
    return [x - a.side, a.dist - fwd, down - a.above]


def hand_to_nodes(P):
    """21 level-frame points (or None) -> (20 finger nodes + wrist) [21,3], valid [21] in preprocessing order."""
    X = np.zeros((21, 3), np.float32)
    V = np.zeros(21, bool)
    k = 0
    for f in FINGERS:
        for idx in MP_START[f]:
            if idx is None:
                w, m = P[0], P[MP_START[f][1]]
                if w is not None and m is not None:
                    X[k] = [wi + META_T[f] * (mi - wi) for wi, mi in zip(w, m)]
                    V[k] = True
            elif P[idx] is not None:
                X[k], V[k] = P[idx], True
            k += 1
    if P[0] is not None:
        X[20], V[20] = P[0], True
    return X, V


class RT(Node):
    def __init__(self, a):
        super().__init__("rt_gesture")
        self.a = a
        self.K = None
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.expanduser(a.model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.net, ck = load_checkpoint(os.path.expanduser(a.ckpt))
        self.names = ck["class_names"]
        self.subset = [c for c in a.subset.split(",") if c in self.names]
        self.sub_idx = torch.tensor([self.names.index(c) for c in self.subset])
        self.buf = deque()                      # (stamp, X[42,3] level frame, V[42])
        self.speed = 0.0                        # 90th-percentile node speed (mm/s), smoothed
        self.state, self.seg_start, self.still_since = "IDLE", None, None
        self.result, self.result_t, self.seg_len, self.result_wall = None, -1e9, 0, -1e9
        self.last_c = {}                        # hand identity tracking (level-frame centres)
        self.m = None                           # running mean hand position (level frame)
        self.probs = None
        self.last_pred = 0.0
        self.last_ts = -1
        self.fps, self.t_prev = 0.0, time.time()
        self.out = sys.stdout.buffer
        self.last_disp = 0.0
        self.wrist_ok = True
        self.nseg = 0
        self.send = [c for c in a.send.split(",") if c] if a.send else []
        self.pub = self.create_publisher(String, a.topic, 10) if self.send else None
        self.pause_until = -1e9                 # stamp until which recognition is paused (robot moving -> camera moves)
        self.sent_msg, self.sent_ok = "", False
        self.robot_busy = False
        self.create_subscription(Bool, "/robot_busy", self.on_busy, 10)
        if self.pub:
            print(f"[rt_gesture] will publish {self.send} on {a.topic} when subset conf >= {a.thr} and it is also the all-class top; "
                  f"pause {a.cooldown} s after each command", file=sys.stderr, flush=True)
        if a.save_dir:
            os.makedirs(os.path.expanduser(a.save_dir), exist_ok=True)
        print(f"[rt_gesture] mode={a.mode} subset={a.subset} display {a.disp_fps} fps. Waiting for camera...", file=sys.stderr, flush=True)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_info, qos_profile_sensor_data)
        cs = message_filters.Subscriber(self, Image, "/camera/color/image_raw", qos_profile=qos_profile_sensor_data)
        ds = message_filters.Subscriber(self, Image, "/camera/depth_registered/image_rect", qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([cs, ds], queue_size=5, slop=0.05)
        self.sync.registerCallback(self.on_frame)

    def on_busy(self, msg):
        self.robot_busy = bool(msg.data)

    def on_info(self, msg):
        self.K = list(msg.k)

    def assign(self, hands):
        """hands: list of (X21, V21, centre) -> dict side -> (X21, V21), identity kept continuous by position."""
        cs = [h[2] for h in hands]
        if len(hands) == 2:
            if "left" in self.last_c and "right" in self.last_c:
                keep = np.linalg.norm(cs[0] - self.last_c["left"]) + np.linalg.norm(cs[1] - self.last_c["right"])
                swap = np.linalg.norm(cs[0] - self.last_c["right"]) + np.linalg.norm(cs[1] - self.last_c["left"])
                il = 0 if keep <= swap else 1
            else:
                il = int(np.argmax([cs[0][0], cs[1][0]]))      # left hand has the larger x
            sides = {il: "left", 1 - il: "right"}
        elif self.last_c:
            sides = {0: min(self.last_c, key=lambda k: np.linalg.norm(cs[0] - self.last_c[k]))}
        else:
            sides = {0: "left" if cs[0][0] > 0 else "right"}
        out = {}
        for i, s in sides.items():
            out[s] = hands[i][:2]
            self.last_c[s] = cs[i]
        return out

    def classify(self, frames):
        """frames: list of (stamp, X, V) -> softmax over all classes (torch), using the virtual Leap pitch."""
        a = self.a
        phi = math.atan2(self.m[2], self.m[1])
        c, s = math.cos(phi), math.sin(phi)
        r = math.hypot(self.m[1], self.m[2])
        idx = np.linspace(0, len(frames) - 1, T).astype(int)
        X = np.stack([frames[i][1] for i in idx])
        V = np.stack([frames[i][2] for i in idx])
        Y = X[..., 1] * c + X[..., 2] * s + (a.hand_dist - r)
        Z = X[..., 2] * c - X[..., 1] * s
        Xv = np.stack([X[..., 0], Y, Z], -1) * V[..., None]
        xt = torch.tensor(Xv.tolist(), dtype=torch.float32)[None]
        vt = torch.tensor(V.tolist(), dtype=torch.bool)[None]
        with torch.no_grad():
            return torch.softmax(self.net(xt, vt), 1)[0]

    def segment_step(self, now):
        """IDLE -> MOVING when hands move; MOVING -> classify the whole movement once hands are still again."""
        a = self.a
        if self.state == "IDLE":
            if self.speed > a.start_speed:
                self.state, self.seg_start, self.still_since = "MOVING", now, None
        elif self.state == "MOVING":
            if self.speed < a.stop_speed:
                self.still_since = self.still_since or now
            else:
                self.still_since = None
            done = (self.still_since is not None and now - self.still_since >= a.still) or now - self.seg_start > a.max_len
            if done:
                frames = [f for f in self.buf if self.seg_start - a.pre <= f[0] <= now]
                moved = (self.still_since or now) - self.seg_start
                self.state = "IDLE"
                if moved >= a.min_len and len(frames) >= a.min_frames and self.m is not None:
                    self.result, self.result_t, self.seg_len = self.classify(frames), now, len(frames)
                    self.result_wall = time.time()
                    self.report(frames, moved)
                else:
                    print(f"[rt_gesture] movement ignored: {moved:.2f} s, {len(frames)} frames (too short)", file=sys.stderr, flush=True)

    def report(self, frames, moved):
        p = self.result
        ps = p[self.sub_idx] / p[self.sub_idx].sum()
        o = torch.argsort(ps, descending=True)
        top = torch.argsort(p, descending=True)[:3]
        V = np.stack([f[2] for f in frames])
        nh = [int(V[:, :20].any(1).mean() * 100), int(V[:, 20:40].any(1).mean() * 100)]
        wr = [int(V[:, 40].mean() * 100), int(V[:, 41].mean() * 100)]
        self.nseg += 1
        print(f"[rt_gesture] #{self.nseg} moved {moved:.2f} s, {len(frames)} frames | hands present L/R {nh[0]}/{nh[1]} % | wrist L/R {wr[0]}/{wr[1]} %"
              f" | subset: " + ", ".join(f"{self.subset[int(j)]} {float(ps[j]):.2f}" for j in o[:3]) +
              f" | all-class: " + ", ".join(f"{self.names[int(j)]} {float(p[j]):.2f}" for j in top), file=sys.stderr, flush=True)
        if self.pub:
            best, conf, alltop = self.subset[int(o[0])], float(ps[o[0]]), self.names[int(top[0])]
            if best not in self.send:
                self.sent_ok, self.sent_msg = False, f"{best}: no robot action"
            elif conf < self.a.thr:
                self.sent_ok, self.sent_msg = False, f"NOT SENT: {best} conf {conf:.2f} < {self.a.thr}"
            elif alltop != best and not self.a.no_top_check:
                self.sent_ok, self.sent_msg = False, f"NOT SENT: all-class top is {alltop}, not {best}"
            else:
                self.pub.publish(String(data=best))
                self.pause_until = frames[-1][0] + self.a.cooldown
                self.sent_ok, self.sent_msg = True, f"SENT {best} -> robot (pause {self.a.cooldown:.0f} s)"
            print(f"[rt_gesture]    {self.sent_msg}", file=sys.stderr, flush=True)
        if self.a.save_dir:
            fn = os.path.join(os.path.expanduser(self.a.save_dir), time.strftime("seg_%H%M%S") + f"_{self.subset[int(o[0])]}.npz")
            np.savez(fn, t=np.array([f[0] for f in frames]), X=np.stack([f[1] for f in frames]), V=V,
                     m=np.array(self.m), probs=np.array(p.tolist()), names=np.array(self.names))

    def predict(self, now):
        a = self.a
        while self.buf and self.buf[0][0] < now - a.win:
            self.buf.popleft()
        if len(self.buf) < a.min_frames or self.m is None:
            return None
        phi = math.atan2(self.m[2], self.m[1])            # pitch of the virtual Leap towards the hands
        c, s = math.cos(phi), math.sin(phi)
        r = math.hypot(self.m[1], self.m[2])
        idx = np.linspace(0, len(self.buf) - 1, T).astype(int)
        X = np.stack([self.buf[i][1] for i in idx])
        V = np.stack([self.buf[i][2] for i in idx])
        Y = X[..., 1] * c + X[..., 2] * s + (a.hand_dist - r)
        Z = X[..., 2] * c - X[..., 1] * s
        Xv = np.stack([X[..., 0], Y, Z], -1) * V[..., None]
        xt = torch.tensor(Xv.tolist(), dtype=torch.float32)[None]   # .tolist(): no numpy<->torch ABI coupling
        vt = torch.tensor(V.tolist(), dtype=torch.bool)[None]
        with torch.no_grad():
            p = torch.softmax(self.net(xt, vt), 1)[0]
        self.probs = p if self.probs is None else a.smooth * self.probs + (1 - a.smooth) * p
        return math.degrees(phi)

    def on_frame(self, cmsg, dmsg):
        if self.K is None:
            return
        a = self.a
        rgb, depth = color_to_rgb(cmsg), depth_to_mm(dmsg)
        if depth.shape != rgb.shape[:2]:
            return
        H, W = depth.shape
        stamp = cmsg.header.stamp.sec + cmsg.header.stamp.nanosec * 1e-9
        ts = int(stamp * 1000)
        ts = ts if ts > self.last_ts else self.last_ts + 1
        self.last_ts = ts
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts)

        hands, draw = [], []
        wrist_missing = False
        for lms in res.hand_landmarks:
            uv, P = [], []
            for q in lms:
                u, v = q.x * W, q.y * H
                z = depth_at(depth, u, v, 4, 150.0, 2000.0)[0]
                uv.append((u, v))
                P.append(to_level(backproject(u, v, z, self.K), a) if z is not None else None)
            Xh, Vh = hand_to_nodes(P)
            draw.append((uv, P))
            if not Vh[20]:
                wrist_missing = True
            if Vh.any():
                hands.append((Xh, Vh, Xh[Vh].mean(0)))
        if hands:
            sides = self.assign(hands)
            X = np.zeros((42, 3), np.float32)
            V = np.zeros(42, bool)
            for s, (Xh, Vh) in sides.items():
                fi, wi = (slice(0, 20), 40) if s == "left" else (slice(20, 40), 41)
                X[fi], V[fi] = Xh[:20], Vh[:20]
                X[wi], V[wi] = Xh[20], Vh[20]
            if self.buf:                                   # p90 speed of nodes visible in both frames
                t0, X0, V0 = self.buf[-1]
                both = V & V0
                if both.any() and stamp > t0:
                    sp = np.linalg.norm(X[both] - X0[both], axis=1) / (stamp - t0)
                    self.speed = 0.5 * self.speed + 0.5 * float(np.percentile(sp, 90))
            else:
                self.speed = 0.0
            self.buf.append((stamp, X, V))
            cen = X[V].mean(0)
            self.m = cen if self.m is None else (1 - a.adapt) * self.m + a.adapt * cen

        if not hands:
            self.speed = 0.0
        if self.robot_busy:                                # robot executing: pause, then give the user time to get ready
            self.pause_until = max(self.pause_until, stamp + a.settle)
        if stamp < self.pause_until:                       # robot (and camera on it) moving: ignore everything
            self.buf.clear()
            self.state, self.speed, self.still_since = "PAUSED", 0.0, None
        elif self.state == "PAUSED":
            self.state = "IDLE"
        if a.mode == "segment" and self.state != "PAUSED":
            while self.buf and self.buf[0][0] < stamp - (a.max_len + a.pre + 1.0):
                self.buf.popleft()
            self.segment_step(stamp)
        elif a.mode == "sliding" and stamp - self.last_pred >= a.every:
            self.predict(stamp)
            self.last_pred = stamp
        self.wrist_ok = not wrist_missing
        t = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(t - self.t_prev, 1e-3)
        self.t_prev = t
        if t - self.last_disp >= 1.0 / self.a.disp_fps:
            self.last_disp = t
            self.show(rgb, draw, len(self.buf))

    def show(self, rgb, draw, n):
        img = np.ascontiguousarray(rgb[:, :, ::-1])
        for uv, P in draw:
            for i, j in EDGES:
                cv2.line(img, tuple(map(int, uv[i])), tuple(map(int, uv[j])), (255, 255, 255), 2)
            for (u, v), p in zip(uv, P):
                cv2.circle(img, (int(u), int(v)), 6, (0, 200, 0) if p is not None else (0, 0, 255), -1)
        left = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        panel = np.full((360, 640, 3), 30, np.uint8)
        if self.a.mode == "segment":
            stc = {"MOVING": (0, 200, 255), "PAUSED": (0, 0, 255)}.get(self.state, (160, 160, 160))
            cv2.putText(panel, f"{self.fps:4.1f} fps | hands {len(draw)} | speed {self.speed:4.0f} mm/s | {self.state}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, stc, 1)
            fresh = self.result is not None and time.time() - self.result_wall < self.a.show
            probs = self.result if fresh else None
            if probs is None:
                paused = "robot moving: wait" if self.robot_busy else "get ready..."
                msg = {"MOVING": "gesture... then hold still", "PAUSED": paused}.get(self.state, "ready: do one gesture")
                cv2.putText(panel, msg, (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                if self.state == "MOVING" and self.buf:
                    now = self.buf[-1][0]
                    cv2.putText(panel, f"gesture time {now - self.seg_start:4.1f} s (max {self.a.max_len:.0f} s)", (12, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1)
                    held = (now - self.still_since) if self.still_since else 0.0
                    frac = min(held / self.a.still, 1.0)
                    cv2.putText(panel, "hold still to finish:", (12, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
                    cv2.rectangle(panel, (230, 170), (230 + int(300 * frac), 190), (0, 200, 0), -1)
                    cv2.rectangle(panel, (230, 170), (530, 190), (200, 200, 200), 1)
            if not self.wrist_ok:
                cv2.putText(panel, "wrist not visible: lower hands / move away", (12, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(panel, f"{self.fps:4.1f} fps | window {self.a.win:.1f}s, {n} frames | hands {len(draw)}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            probs = self.probs if n >= self.a.min_frames else None
            if probs is None:
                cv2.putText(panel, "show your hands...", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 255), 2)
        if probs is not None:
            p = probs
            ps = p[self.sub_idx] / p[self.sub_idx].sum()
            order = torch.argsort(ps, descending=True)
            best = self.subset[int(order[0])]
            conf = float(ps[order[0]])
            col = (0, 220, 0) if conf >= self.a.thr else (0, 200, 255)
            cv2.putText(panel, f"{best} {DESC.get(best, '')}", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
            extra = f" | {self.seg_len} frames" if self.a.mode == "segment" else ""
            if self.pub and self.a.mode == "segment" and self.sent_msg:
                cv2.putText(panel, self.sent_msg, (12, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0) if self.sent_ok else (0, 0, 255), 2)
            cv2.putText(panel, f"subset conf {conf:.2f} | all-class top: {self.names[int(p.argmax())]} {float(p.max()):.2f}{extra}",
                        (12, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            for k, j in enumerate(order[:6]):
                y = 150 + 32 * k
                c = self.subset[int(j)]
                w = int(380 * float(ps[j]))
                cv2.rectangle(panel, (150, y - 18), (150 + w, y + 4), (0, 160, 0) if k == 0 else (110, 110, 110), -1)
                cv2.putText(panel, f"{c} {DESC.get(c, '')[:11]}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
                cv2.putText(panel, f"{float(ps[j]):.2f}", (540, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        try:
            self.out.write(np.hstack([left, panel]).tobytes())
            self.out.flush()
        except BrokenPipeError:
            raise SystemExit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, default=520.0)
    ap.add_argument("--above", type=float, default=110.0)
    ap.add_argument("--tilt", type=float, default=65.0)
    ap.add_argument("--side", type=float, default=0.0)
    ap.add_argument("--hand-dist", type=float, default=368.0)
    ap.add_argument("--mode", choices=["segment", "sliding"], default="segment",
                    help="segment: classify each complete movement once; sliding: classify the last --win s continuously")
    ap.add_argument("--start-speed", type=float, default=150.0, help="mm/s: movement starts above this")
    ap.add_argument("--stop-speed", type=float, default=90.0, help="mm/s: hands count as still below this")
    ap.add_argument("--still", type=float, default=1.5, help="s of stillness that ends a gesture")
    ap.add_argument("--pre", type=float, default=0.5, help="s of frames kept before the movement started")
    ap.add_argument("--min-len", type=float, default=0.3, help="s: shorter movements are ignored")
    ap.add_argument("--max-len", type=float, default=8.0, help="s: a gesture is classified after this at the latest")
    ap.add_argument("--show", type=float, default=4.0, help="s the result stays on screen")
    ap.add_argument("--disp-fps", type=float, default=10.0, help="window refresh rate (processing still uses every frame)")
    ap.add_argument("--save-dir", default=os.path.join(ROOT, "recordings", "rt_segments"), help="each classified gesture is saved here ('' = off)")
    ap.add_argument("--send", default="", help="comma list of gestures to publish as robot commands ('' = never publish)")
    ap.add_argument("--no-top-check", action="store_true", help="also send when the all-class top differs (less safe)")
    ap.add_argument("--topic", default="/gesture_cmd", help="std_msgs/String topic for robot commands")
    ap.add_argument("--cooldown", type=float, default=2.0, help="s recognition is paused after a command (until /robot_busy arrives)")
    ap.add_argument("--settle", type=float, default=2.0, help="s after the robot is back before a new gesture is accepted")
    ap.add_argument("--win", type=float, default=2.0, help="sliding mode: window length in seconds")
    ap.add_argument("--every", type=float, default=0.25, help="predict every ... seconds")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--smooth", type=float, default=0.5, help="0 = no smoothing of probabilities")
    ap.add_argument("--adapt", type=float, default=0.02, help="speed of the running hand-position average")
    ap.add_argument("--thr", type=float, default=0.6, help="confidence shown in green above this")
    ap.add_argument("--subset", default="G11,G17,G18,G37,G45,G46")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "hand_landmarker.task"))
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "models", "gesture_physics_vrgd.pt"))
    ap.add_argument("--jetson-dir", default=os.path.join(ROOT, "models"))
    a, ros_args = ap.parse_known_args()
    sys.path.insert(0, os.path.expanduser(a.jetson_dir))
    global load_checkpoint
    from jetson_model import load_checkpoint
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = RT(a)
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
