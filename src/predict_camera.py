#!/usr/bin/env python3
"""Step 5: camera recording (converted by to_vrgd.py) -> X [1,40,42,3], V [1,40,42] -> PI-ST-GNN prediction.

Run in the gnn env, inside the folder that has jetson_model.py, the checkpoint and test_sequences_vrgd.pt:
  python predict_camera.py /path/to/frames_vrgd_facing.json [--true G39]

It also (1) checks the checkpoint on your saved test split, and (2) compares the camera sample's coordinates
with the test samples of the same class, so a domain gap is visible before you trust a prediction.
"""
import argparse, json
import numpy as np
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "models"))  # models/jetson_model.py
from jetson_model import load_checkpoint

FINGERS = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
BONES = ["Metacarpal", "Proximal", "Intermediate", "Distal"]
NODE_NAMES = [f"{h}_{f}_{b}" for h in ["left", "right"] for f in FINGERS for b in BONES] + ["left_wrist", "right_wrist"]
T = 40


def json_to_xv(path):
    """Same rules as preprocessing.py: missing node -> [0,0,0]; frames with no node at all are skipped;
    resample by picking indices np.linspace(0, n-1, T).astype(int)."""
    frames = json.load(open(path))
    xs, vs = [], []
    for fr in frames:
        x = np.zeros((42, 3), np.float32)
        v = np.zeros(42, bool)
        for side, hd in fr.get("hands", {}).items():
            if hd.get("wrist_position"):
                i = NODE_NAMES.index(f"{side}_wrist")
                x[i], v[i] = hd["wrist_position"], True
            for f in FINGERS:
                for b in hd["fingers"][f]["bones"]:
                    if b.get("start"):
                        i = NODE_NAMES.index(f"{side}_{f}_{b['name']}")
                        x[i], v[i] = b["start"], True
        if v.any():
            xs.append(x)
            vs.append(v)
    if not xs:
        raise SystemExit("no frame with any hand in " + path)
    idx = np.linspace(0, len(xs) - 1, T).astype(int)
    X = torch.from_numpy(np.stack([xs[i] for i in idx]))[None]
    V = torch.from_numpy(np.stack([vs[i] for i in idx]))[None]
    return X, V, len(xs)


def describe(name, X, V):
    """Mean position of valid nodes per hand + valid fraction, in mm (VR-GD frame)."""
    out = []
    for side, sl in [("left", list(range(0, 20)) + [40]), ("right", list(range(20, 40)) + [41])]:
        v = V[..., sl]
        if v.any():
            p = X[..., sl, :][v].mean(0)
            out.append(f"{side}: mean ({p[0]:6.0f},{p[1]:6.0f},{p[2]:6.0f})  valid {v.float().mean():.2f}")
        else:
            out.append(f"{side}: absent")
    print(f"  {name:22s} " + " | ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", help="frames_vrgd_*.json from to_vrgd.py (ONE repetition)")
    ap.add_argument("--ckpt", default="gesture_physics_vrgd.pt")
    ap.add_argument("--test", default="test_sequences_vrgd.pt")
    ap.add_argument("--true", default=None, help="true class name, e.g. G39")
    ap.add_argument("--subset", default="G39,G40,G41,G42,G45,G46", help="classes used on the robot")
    ap.add_argument("--skip-test", action="store_true")
    a = ap.parse_args()

    net, ck = load_checkpoint(a.ckpt)
    names = ck["class_names"]
    test = torch.load(a.test, map_location="cpu", weights_only=False)
    if test["class_names"] != names:
        raise SystemExit("class order differs between checkpoint and test file")

    if not a.skip_test:   # 1) the checkpoint still reproduces its test accuracy
        with torch.no_grad():
            pred = torch.cat([net(test["X"][i:i + 128].float(), test["V"][i:i + 128].bool()).argmax(1)
                              for i in range(0, len(test["Y"]), 128)])
        Y = test["Y"]
        print(f"[1] checkpoint on saved test split: accuracy {(pred == Y).float().mean():.3f} (n={len(Y)})")
        sub = [names.index(c) for c in a.subset.split(",") if c in names]
        msk = torch.isin(Y, torch.tensor(sub))
        if msk.any():
            print(f"    on robot classes {a.subset}: {(pred[msk] == Y[msk]).float().mean():.3f} (n={int(msk.sum())})")

    X, V, n = json_to_xv(a.sample)  # 2) camera sample vs. test samples of the same class
    print(f"[2] camera sample: {n} frames with hands -> resampled to T={T}")
    describe("camera sample", X, V)
    if a.true in names:
        c = names.index(a.true)
        sel = test["Y"] == c
        describe(f"test set {a.true} (n={int(sel.sum())})", test["X"][sel], test["V"][sel].bool())

    with torch.no_grad():       # 3) prediction
        p = torch.softmax(net(X.float(), V), dim=1)[0]
    top = torch.topk(p, 5)
    print("[3] prediction, all classes:")
    for s, i in zip(top.values, top.indices):
        print(f"    {names[i]:4s} {s:.3f}" + ("   <- true" if names[i] == a.true else ""))
    sub = [names.index(c) for c in a.subset.split(",") if c in names]
    ps = p[sub] / p[sub].sum()
    order = torch.argsort(ps, descending=True)
    print(f"[3b] restricted to robot classes ({a.subset}), renormalised:")
    for j in order[:3]:
        print(f"    {names[sub[j]]:4s} {ps[j]:.3f}")
    if a.true in names:
        print(f"    rank of {a.true} among all classes: {int((p > p[names.index(a.true)]).sum()) + 1}")


if __name__ == "__main__":
    main()
