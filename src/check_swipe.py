#!/usr/bin/env python3
"""Compare live-window gesture segments (recordings/rt_segments/*.npz) with the VR-GD test samples of one class.
Looks at the index finger (Distal start node) of each hand: how far it moves along x/y/z, and in which x direction.
x = user's left (+) / right (-), y = forward, z = down (VR-GD head frame; x is the same before and after look-at-hands)."""
import argparse, glob, os, sys
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder
ap = argparse.ArgumentParser()
ap.add_argument("--cls", default="G39")
ap.add_argument("--n", type=int, default=6, help="how many of the newest segments")
ap.add_argument("--seg-dir", default=os.path.join(ROOT, "recordings", "rt_segments"))
ap.add_argument("--test", default=os.path.join(ROOT, "models", "test_sequences_vrgd.pt"))
a = ap.parse_args()
IDX = {"left": (7, 40), "right": (27, 41)}          # (index Distal start node, wrist node)

def hand_stats(X, V, side):
    k, w = IDX[side]
    ok = V[:, k]
    if ok.mean() < 0.3:
        return None
    p = X[ok, k]
    rng = p.max(0) - p.min(0)
    far = p[np.argmax(np.abs(p[:, 0] - p[0, 0])), 0] - p[0, 0]      # signed x of the farthest point from the start
    return ok.mean(), V[:, w].mean(), rng, far, p.mean(0)

def line(tag, st):
    if st is None:
        return f"  {tag:5s}: not visible"
    pres, wr, rng, far, mean = st
    d = "to user's LEFT " if far > 0 else "to user's RIGHT"
    return (f"  {tag:5s}: present {pres:.2f} wrist {wr:.2f} | moves x {rng[0]:4.0f} y {rng[1]:4.0f} z {rng[2]:4.0f} mm"
            f" | first goes {d} ({far:+.0f} mm) | mean pos {mean.round(0)}")

d = torch.load(os.path.expanduser(a.test), weights_only=False)
names = list(d["class_names"])
s = torch.as_tensor(d["Y"]) == names.index(a.cls)
Xt, Vt = d["X"][s].float().numpy(), d["V"][s].bool().numpy()
print(f"=== VR-GD test set {a.cls}: {len(Xt)} samples (each resampled to 40 frames) ===")
for side in ["left", "right"]:
    S = [hand_stats(x, v, side) for x, v in zip(Xt, Vt)]
    S = [q for q in S if q is not None]
    if not S:
        print(f"  {side:5s}: not visible"); continue
    rng = np.median([q[2] for q in S], 0); far = np.array([q[3] for q in S])
    print(f"  {side:5s}: visible in {len(S)}/{len(Xt)} samples | median moves x {rng[0]:4.0f} y {rng[1]:4.0f} z {rng[2]:4.0f} mm"
          f" | goes to user's RIGHT in {np.mean(far < 0):.0%} of samples | median mean pos {np.median([q[4] for q in S], 0).round(0)}")

files = sorted(glob.glob(os.path.join(os.path.expanduser(a.seg_dir), "seg_*.npz")), key=os.path.getmtime)[-a.n:]
print(f"\n=== your {len(files)} newest live segments ===")
for f in files:
    z = np.load(f)
    X, V, p, nm = z["X"], z["V"], z["probs"], list(z["names"])
    top = np.argsort(p)[::-1][:3]
    print(f"{os.path.basename(f)}: {z['t'][-1]-z['t'][0]:.2f} s, {len(X)} frames | all-class top: " +
          ", ".join(f"{nm[i]} {p[i]:.2f}" for i in top) + f" | {a.cls} {p[nm.index(a.cls)]:.2f}")
    for side in ["left", "right"]:
        print(line(side, hand_stats(X, V, side)))
