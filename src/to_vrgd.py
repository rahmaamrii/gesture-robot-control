#!/usr/bin/env python3
"""Step 3: frames.jsonl (camera frame, mm, from hand3d_node.py) -> VR-GD head-mounted Leap frame
(+x = user's left, +y = forward from forehead, +z = down) -> JSON that preprocessing.py reads.

Missing points are written as null, so preprocessing.py fills them with [0,0,0].
A sidecar *_mask.json gives node_valid (42 nodes, FIXED_NODE_NAMES order) for the frames preprocessing keeps.

Setups (measure with a tape; mm and degrees):
  --setup ego     camera above/behind the head, looking forward like the user
                  --behind  how far the lens is behind the forehead
                  --above   how far the lens is above the forehead
  --setup facing  camera in front of the user, looking at the user
                  --dist    horizontal distance lens -> forehead
                  --above   how far the LENS is above the forehead (negative if below)
  --tilt          camera pitched down by this angle (0 = level)
  --side          lateral offset of the forehead from the optical axis, in camera x (usually 0)
"""
import argparse, json, math, os
import numpy as np

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
BONES = ["Metacarpal", "Proximal", "Intermediate", "Distal"]
# MediaPipe landmark used as the START of each Leap bone
MP_START = {
    "Thumb": [1, 1, 2, 3],            # Leap thumb metacarpal has zero length: start == proximal start (CMC)
    "Index": [None, 5, 6, 7],
    "Middle": [None, 9, 10, 11],
    "Ring": [None, 13, 14, 15],
    "Pinky": [None, 17, 18, 19],
}
# Metacarpal base = wrist + t * (MCP - wrist); t measured on VR-GD file hand_data_20250320_145320.json
META_T = {"Index": 0.34, "Middle": 0.30, "Ring": 0.35, "Pinky": 0.37}
NODE_NAMES = [f"{h}_{f}_{b}" for h in ["left", "right"] for f in FINGERS for b in BONES] + ["left_wrist", "right_wrist"]


def cam_to_vrgd(p, a):
    """p: [x,y,z] in camera optical frame (x right, y down, z forward), mm."""
    x, y, z = p
    if a.rot180:                                  # camera mounted upside down: image rotated 180 deg
        x, y = -x, -y
    t = math.radians(a.tilt)
    fwd = z * math.cos(t) - y * math.sin(t)      # level forward along the camera's viewing direction
    down = y * math.cos(t) + z * math.sin(t)     # level down
    if a.setup == "ego":                          # camera looks the same way as the user
        return [-(x - a.side), fwd - a.behind, down - a.above]
    else:                                         # camera faces the user: image right = user's left
        return [x - a.side, a.dist - fwd, down - a.above]


def convert_hand(h, a):
    P = [None if q is None else cam_to_vrgd(q, a) for q in h["xyz_mm"]]
    wrist = P[0]
    fingers = {}
    for f in FINGERS:
        bones = []
        for b, idx in zip(BONES, MP_START[f]):
            if idx is None:   # approximate metacarpal base
                mcp = P[MP_START[f][1]]
                start = None if (wrist is None or mcp is None) else \
                    [round(w + META_T[f] * (m - w), 2) for w, m in zip(wrist, mcp)]
            else:
                start = None if P[idx] is None else [round(c, 2) for c in P[idx]]
            bones.append({"name": b, "start": start})
        fingers[f] = {"bones": bones}
    return {"wrist_position": None if wrist is None else [round(c, 2) for c in wrist], "fingers": fingers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", help="frames.jsonl from hand3d_node.py")
    ap.add_argument("--out", help="output .json (default: next to input)")
    ap.add_argument("--setup", choices=["ego", "facing"], required=True)
    ap.add_argument("--behind", type=float, default=0.0)
    ap.add_argument("--above", type=float, default=0.0)
    ap.add_argument("--dist", type=float, default=0.0)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--side", type=float, default=0.0)
    ap.add_argument("--t0", type=float, default=None, help="keep frames from t0 s after start")
    ap.add_argument("--t1", type=float, default=None, help="... up to t1 s after start")
    ap.add_argument("--rot180", action="store_true", help="camera image is upside down")
    ap.add_argument("--look-at-hands", action="store_true",
                    help="pitch the virtual head-mounted Leap down so it looks at the hands (as VR-GD users did)")
    ap.add_argument("--hand-dist", type=float, default=0.0,
                    help="with --look-at-hands: place the virtual Leap this far (mm) from the mean hand position (0 = measured)")
    ap.add_argument("--track-hands", action="store_true",
                    help="keep left/right identity consistent over time (by position), instead of trusting MediaPipe per frame")
    ap.add_argument("--swap-labels", action="store_true", help="swap MediaPipe Left/Right before fixing duplicates")
    a = ap.parse_args()
    if a.setup == "facing" and a.dist <= 0:
        ap.error("--setup facing needs --dist (lens -> forehead, mm)")

    rows = [json.loads(l) for l in open(a.frames) if l.strip()]
    t_start = rows[0]["stamp"] if rows else 0.0
    out_frames, mask, n_dup = [], [], 0
    last, n_trk = {}, 0
    for r in rows:
        t = r["stamp"] - t_start
        if (a.t0 is not None and t < a.t0) or (a.t1 is not None and t > a.t1):
            continue
        conv = []
        for h in r["hands"]:
            lab = h.get("label_raw", h["label"])
            if a.swap_labels:
                lab = {"Left": "Right", "Right": "Left"}.get(lab, lab)
            conv.append([lab.lower(), h.get("score", 0.0), convert_hand(h, a)])
        if a.track_hands and conv:
            def _cen(hd):
                q = [b["start"] for fd in hd["fingers"].values() for b in fd["bones"] if b["start"]]
                q += [hd["wrist_position"]] if hd["wrist_position"] else []
                return np.mean(q, 0) if q else None
            cs = [_cen(c[2]) for c in conv]
            before = [c[0] for c in conv]
            if len(conv) == 2 and cs[0] is not None and cs[1] is not None:
                if "left" in last and "right" in last:   # keep identities continuous (works even if hands cross)
                    keep = np.linalg.norm(cs[0] - last["left"]) + np.linalg.norm(cs[1] - last["right"])
                    swap = np.linalg.norm(cs[0] - last["right"]) + np.linalg.norm(cs[1] - last["left"])
                    il = 0 if keep <= swap else 1
                else:                                    # first time: left hand has the larger x
                    il = int(np.argmax([cs[0][0], cs[1][0]]))
                conv[il][0], conv[1 - il][0] = "left", "right"
            elif len(conv) == 1 and cs[0] is not None and last:
                conv[0][0] = min(last, key=lambda k: np.linalg.norm(cs[0] - last[k]))
            n_trk += sum(b != c[0] for b, c in zip(before, conv))
            for c, cc in zip(conv, cs):
                if cc is not None:
                    last[c[0]] = cc
        # resolve duplicate labels by position: in the VR-GD frame the LEFT hand has the larger x
        if len(conv) == 2 and conv[0][0] == conv[1][0]:
            n_dup += 1
            xs = [c[2]["wrist_position"][0] if c[2]["wrist_position"] else
                  np.nanmean([b["start"][0] for fd in c[2]["fingers"].values() for b in fd["bones"] if b["start"]] or [np.nan])
                  for c in conv]
            if not any(np.isnan(xs)):
                i_left = int(np.argmax(xs))
                conv[i_left][0], conv[1 - i_left][0] = "left", "right"
        hands = {}
        for lab, score, hd in sorted(conv, key=lambda c: -c[1]):   # keep the more confident hand per side
            hands.setdefault(lab, hd)
        frame = {"stamp": r["stamp"], "hands": hands}
        out_frames.append(frame)
        # node_valid, aligned with frames preprocessing.py keeps (it skips frames with no position at all)
        valid = []
        for name in NODE_NAMES:
            parts = name.split("_")
            hd = hands.get(parts[0])
            if hd is None:
                valid.append(0)
            elif parts[1] == "wrist":
                valid.append(int(hd["wrist_position"] is not None))
            else:
                b = next(x for x in hd["fingers"][parts[1]]["bones"] if x["name"] == parts[2])
                valid.append(int(b["start"] is not None))
        if any(valid):
            mask.append(valid)

    if a.look_at_hands:   # rotate about x so the mean hand position lies on the forward (y) axis
        pts = [q for f in out_frames for hd in f["hands"].values()
               for q in ([hd["wrist_position"]] if hd["wrist_position"] else []) +
               [b["start"] for fd in hd["fingers"].values() for b in fd["bones"] if b["start"]]]
        m = np.mean(pts, 0)
        phi = math.atan2(m[2], m[1])
        c, s_ = math.cos(phi), math.sin(phi)
        rot = lambda q: [round(q[0], 2), round(q[1] * c + q[2] * s_, 2), round(q[2] * c - q[1] * s_, 2)]
        for f in out_frames:
            for hd in f["hands"].values():
                if hd["wrist_position"]:
                    hd["wrist_position"] = rot(hd["wrist_position"])
                for fd in hd["fingers"].values():
                    for b in fd["bones"]:
                        if b["start"]:
                            b["start"] = rot(b["start"])
        r = float(np.linalg.norm(m[1:]))
        dy = (a.hand_dist - r) if a.hand_dist > 0 else 0.0
        if dy:
            for f in out_frames:
                for hd in f["hands"].values():
                    if hd["wrist_position"]:
                        hd["wrist_position"][1] = round(hd["wrist_position"][1] + dy, 2)
                    for fd in hd["fingers"].values():
                        for b in fd["bones"]:
                            if b["start"]:
                                b["start"][1] = round(b["start"][1] + dy, 2)
        print(f"look-at-hands: virtual Leap pitched down by {math.degrees(phi):.1f} deg (hands {r:.0f} mm from forehead" + (f", moved to {a.hand_dist:.0f} mm)" if dy else ")"))
    out = a.out or os.path.splitext(a.frames)[0] + f"_vrgd_{a.setup}.json"
    json.dump(out_frames, open(out, "w"))
    json.dump({"node_names": NODE_NAMES, "valid": mask}, open(os.path.splitext(out)[0] + "_mask.json", "w"))

    # short summary to sanity-check against VR-GD (wrist ~ x +-30 cm, y 30-50 cm forward, z -5..+20 cm)
    print(f"frames in: {len(rows)}  written: {len(out_frames)}  kept by preprocessing: {len(mask)}  duplicate labels fixed: {n_dup}" + (f"  labels changed by tracking: {n_trk}" if a.track_hands else ""))
    for side in ["left", "right"]:
        W = np.array([f["hands"][side]["wrist_position"] for f in out_frames
                      if side in f["hands"] and f["hands"][side]["wrist_position"]])
        if len(W):
            print(f"{side:5s} wrist (mm) median {np.round(np.median(W, 0)).tolist()}  n={len(W)}")
    if mask:
        print(f"valid nodes per kept frame: median {int(np.median(np.sum(mask, 1)))}/42")
    print("wrote", out)


if __name__ == "__main__":
    main()
