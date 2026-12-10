#!/usr/bin/env python3
"""Where does a camera sample differ from the test samples of its true class?

  python compare_to_class.py /path/to/frames_vrgd_facing.json --true G17

1) hand SHAPE: each node relative to its own wrist (mean over frames), camera vs. mean of the class
2) MOTION: how far wrist and fingertip-side nodes travel (p95 - p5 per axis), camera vs. median of the class
All in mm, VR-GD frame (+x your left, +y forward, +z down). Uses the label only for this comparison.
"""
import argparse
import torch
from predict_camera import json_to_xv, NODE_NAMES

HANDS = {"left": (list(range(0, 20)), 40), "right": (list(range(20, 40)), 41)}


def rel_shape(X, V, nodes, wrist):
    """[B,20,3] mean over frames of node - wrist (only frames where both are valid); NaN if never valid."""
    ok = V[..., nodes] & V[..., wrist:wrist + 1]
    rel = (X[..., nodes, :] - X[..., wrist:wrist + 1, :]) * ok.unsqueeze(-1)
    cnt = ok.sum(1).unsqueeze(-1).float()
    out = rel.sum(1) / cnt.clamp(min=1)
    out[cnt.expand_as(out) == 0] = float("nan")
    return out


def travel(X, V, node):
    """[B,3] p95 - p5 over time of one node (valid frames only)."""
    res = []
    for b in range(X.shape[0]):
        p = X[b, V[b, :, node], node]
        res.append(p.quantile(0.95, 0) - p.quantile(0.05, 0) if len(p) > 2 else torch.full((3,), float("nan")))
    return torch.stack(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample")
    ap.add_argument("--true", required=True)
    ap.add_argument("--test", default="test_sequences_vrgd.pt")
    a = ap.parse_args()
    t = torch.load(a.test, map_location="cpu", weights_only=False)
    c = t["class_names"].index(a.true)
    Xt, Vt = t["X"][t["Y"] == c].float(), t["V"][t["Y"] == c].bool()
    Xc, Vc, n = json_to_xv(a.sample)
    Vc = Vc.bool()
    print(f"class {a.true}: {len(Xt)} test samples | camera sample: {n} frames with hands")
    for side, (nodes, w) in HANDS.items():
        pres_t = Vt[..., w].float().mean().item()
        pres_c = Vc[..., w].float().mean().item()
        print(f"\n== {side} hand: present in {pres_c:.0%} of camera frames vs {pres_t:.0%} of test frames")
        if pres_t < 0.3 or pres_c < 0.3:
            print("   (rarely present on one side - skipped)")
            continue
        st = torch.nanmean(rel_shape(Xt, Vt, nodes, w), 0)       # [20,3]
        sc = rel_shape(Xc, Vc, nodes, w)[0]
        d = (sc - st).norm(dim=-1)
        order = torch.argsort(torch.nan_to_num(d, nan=-1), descending=True)[:6]
        print("   shape: nodes that differ most from the class mean (relative to wrist):")
        for i in order:
            nm = NODE_NAMES[nodes[i]].split("_", 1)[1]
            print(f"     {nm:22s} diff {d[i]:5.0f} mm | camera {[round(v) for v in sc[i].tolist()]}  test {[round(v) for v in st[i].tolist()]}")
        print(f"   median shape difference over all nodes: {torch.nanmedian(d):.0f} mm")
        print("   motion (p95-p5 travel, x/y/z):")
        for lab, node in [("wrist", w), ("Index_Distal", nodes[7]), ("Middle_Distal", nodes[11]), ("Thumb_Distal", nodes[3])]:
            tt = torch.nanmedian(travel(Xt, Vt, node), 0).values
            tc = travel(Xc, Vc, node)[0]
            print(f"     {lab:14s} camera {[round(v) for v in tc.tolist()]}  test median {[round(v) for v in tt.tolist()]}")


if __name__ == "__main__":
    main()
