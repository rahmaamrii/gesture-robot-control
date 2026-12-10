#!/usr/bin/env python3
"""Batch evaluation of camera recordings named  run_..._G<id>_r<k>  (e.g. run_20261208_141742_G18_r1).

  python eval_camera.py --dist 520 --above 110 --tilt 65            # converts every labelled run, then predicts
  python eval_camera.py --subset G15,G16,G17,G18 --no-convert       # only predict (re-use converted files)

Prints one line per recording, accuracy over all 46 classes and within --subset, and a confusion table.
"""
import argparse, glob, os, re, subprocess, sys
from collections import Counter, defaultdict
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "models"))  # models/jetson_model.py
from jetson_model import load_checkpoint
from predict_camera import json_to_xv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "recordings", "hand3d", "run_*_G*_r*"))
    ap.add_argument("--converter", default=os.path.join(ROOT, "src", "to_vrgd.py"))
    ap.add_argument("--ckpt", default="gesture_physics_vrgd.pt")
    ap.add_argument("--dist", type=float, default=520)
    ap.add_argument("--above", type=float, default=110)
    ap.add_argument("--tilt", type=float, default=65)
    ap.add_argument("--hand-dist", type=float, default=368)
    ap.add_argument("--subset", default=None, help="e.g. G39,G40,G41,G42,G45,G46 (default: the classes recorded)")
    ap.add_argument("--no-convert", action="store_true")
    a = ap.parse_args()

    net, ck = load_checkpoint(a.ckpt)
    names = ck["class_names"]
    runs = sorted(glob.glob(os.path.expanduser(a.runs)))
    items = []
    for r in runs:
        m = re.search(r"_(G\d+)_r(\d+)$", r)
        if not m or m.group(1) not in names:
            continue
        out = os.path.join(r, "frames_vrgd_facing.json")
        if not a.no_convert:
            cmd = [sys.executable, os.path.expanduser(a.converter), os.path.join(r, "frames.jsonl"), "--setup", "facing",
                   "--dist", str(a.dist), "--above", str(a.above), "--tilt", str(a.tilt),
                   "--look-at-hands", "--hand-dist", str(a.hand_dist), "--out", out]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"{os.path.basename(r)}: conversion failed ({res.stderr.strip().splitlines()[-1] if res.stderr else '?'})")
                continue
        if os.path.exists(out):
            items.append((os.path.basename(r), m.group(1), out))
    if not items:
        raise SystemExit("no labelled runs found (rename them like run_..._G18_r1)")

    true_set = sorted({t for _, t, _ in items}, key=lambda s: int(s[1:]))
    subset = a.subset.split(",") if a.subset else true_set
    sub = [names.index(c) for c in subset]
    conf = defaultdict(Counter)
    ok_all = ok_sub = 0
    print(f"{'recording':40s} true  pred(all) p     pred(subset) p")
    for name, t, path in items:
        X, V, n = json_to_xv(path)
        with torch.no_grad():
            p = torch.softmax(net(X.float(), V.bool()), 1)[0]
        pa = names[int(p.argmax())]
        ps = p[sub] / p[sub].sum()
        pb = subset[int(ps.argmax())]
        ok_all += pa == t
        ok_sub += pb == t
        conf[t][pb] += 1
        print(f"{name:40s} {t:5s} {pa:5s} {p.max():.2f}  {pb:5s} {ps.max():.2f}  {'OK' if pb == t else '--'}  ({n} frames)")
    N = len(items)
    print(f"\naccuracy over all 46 classes: {ok_all}/{N} = {ok_all / N:.2f}")
    print(f"accuracy within subset {','.join(subset)}: {ok_sub}/{N} = {ok_sub / N:.2f}")
    print("\nconfusion (rows = true, columns = predicted within subset):")
    print("      " + " ".join(f"{c:>5s}" for c in subset))
    for t in true_set:
        print(f"{t:5s} " + " ".join(f"{conf[t][c]:5d}" for c in subset))


if __name__ == "__main__":
    main()
