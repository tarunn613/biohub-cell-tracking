#!/usr/bin/env python3
"""
Local scorer approximating the competition's combined tracking metric
(edge Jaccard + division Jaccard), computed against a train `.geff` ground truth.

Matching: predicted nodes are matched to GT nodes per timepoint by optimal bipartite
assignment on scaled centroid distance (Z,Y,X = 1.625, 0.40625, 0.40625 um/voxel),
accepted up to MATCH_UM = 7.0 um.

Edge TP = a GT edge (U->V) whose endpoints are BOTH matched (U->u, V->v) and where the
predicted graph contains edge (u->v).  FN = GT edges not TP.

The exact over-prediction penalty is server-side and UNVERIFIED, so FP is reported two ways
that bracket the truth:
  - fp=all      : FP = (#predicted edges) - TP            harsh; punishes every extra edge
  - fp=matched  : FP = predicted edges between two matched nodes that aren't a GT edge
                  lenient; ignores edges that touch un-annotated (extra) detections
Edge Jaccard = TP / (TP + FP + FN).  Also reports node over-prediction ratio.

Usage:
    python3 src/score.py 6bba_12665c0e [more ids...]   # detect+link the TRAIN image, score vs GT
    python3 src/score.py --pred submission.csv <id>    # score an existing submission row-group
"""
import os, sys
from collections import defaultdict
import numpy as np
import zarr

import baseline as B

SCALE = np.array([1.625, 0.40625, 0.40625])
MATCH_UM = float(os.environ.get("MATCH_UM", 7.0))


def load_geff(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    ids = g("nodes/ids")
    t, z, y, x = (g(f"nodes/props/{k}/values") for k in "tzyx")
    nodes = [dict(node_id=int(i), t=int(tt), z=float(zz), y=float(yy), x=float(xx))
             for i, tt, zz, yy, xx in zip(ids, t, z, y, x)]
    edges = [(int(a), int(b)) for a, b in g("edges/ids")]
    return nodes, edges


def _by_time(nodes):
    d = defaultdict(list)
    for n in nodes:
        d[n["t"]].append((n["node_id"], np.array([n["z"], n["y"], n["x"]], float)))
    return d


def match_nodes(pred_nodes, gt_nodes):
    """Return dict pred_id -> gt_id for pairs matched within MATCH_UM (per timepoint)."""
    from scipy.optimize import linear_sum_assignment
    P, G = _by_time(pred_nodes), _by_time(gt_nodes)
    p2g = {}
    for t in set(P) | set(G):
        Pi, Gi = P.get(t, []), G.get(t, [])
        if not Pi or not Gi:
            continue
        pid = [i for i, _ in Pi]; gid = [i for i, _ in Gi]
        pc = np.array([c for _, c in Pi]) * SCALE
        gc = np.array([c for _, c in Gi]) * SCALE
        d = np.sqrt(((pc[:, None] - gc[None, :]) ** 2).sum(2))
        ri, ci = linear_sum_assignment(d)
        for r, c in zip(ri, ci):
            if d[r, c] <= MATCH_UM:
                p2g[pid[r]] = gid[c]
    return p2g


def score(pred_nodes, pred_edges, gt_nodes, gt_edges):
    p2g = match_nodes(pred_nodes, gt_nodes)
    g2p = {v: k for k, v in p2g.items()}                 # gt_id -> pred_id (1-1)
    gt_es = set((int(a), int(b)) for a, b in gt_edges)
    pred_es = set((int(a), int(b)) for a, b in pred_edges)

    TP = sum(1 for (U, V) in gt_es
             if (g2p.get(U), g2p.get(V)) != (None, None)
             and g2p.get(U) is not None and g2p.get(V) is not None
             and (g2p[U], g2p[V]) in pred_es)
    FN = len(gt_es) - TP
    fp_all = len(pred_es) - TP
    fp_matched = sum(1 for (u, v) in pred_es
                     if u in p2g and v in p2g and (p2g[u], p2g[v]) not in gt_es)

    def jac(tp, fp, fn):
        d = tp + fp + fn
        return tp / d if d else 0.0

    # divisions (node with >=2 out-edges)
    go, po = defaultdict(list), defaultdict(list)
    for a, b in gt_edges:  go[int(a)].append(int(b))
    for a, b in pred_edges: po[int(a)].append(int(b))
    gt_div = [p for p, ch in go.items() if len(ch) >= 2]
    dTP = 0
    for P_ in gt_div:
        daughters = set(go[P_]); p = g2p.get(P_)
        if p is None:
            continue
        pred_children_gt = {p2g.get(c) for c in po.get(p, [])}
        if len(daughters & pred_children_gt) >= 2:
            dTP += 1
    dFN = len(gt_div) - dTP
    pred_div = [p for p, ch in po.items() if len(ch) >= 2]
    dFP = len(pred_div) - dTP

    return dict(
        n_pred=len(pred_nodes), n_gt=len(gt_nodes),
        node_ratio=len(pred_nodes) / max(1, len(gt_nodes)),
        matched=len(p2g), gt_matched=len(g2p),
        TP=TP, FN=FN, fp_all=fp_all, fp_matched=fp_matched,
        edge_jac_all=jac(TP, fp_all, FN),
        edge_jac_matched=jac(TP, fp_matched, FN),
        gt_div=len(gt_div), div_TP=dTP, div_FP=dFP, div_FN=dFN,
        div_jac=jac(dTP, dFP, dFN),
    )


def print_row(ds, s):
    print(f"\n=== {ds} ===")
    print(f"  nodes  pred={s['n_pred']:6d}  gt={s['n_gt']:5d}  ratio={s['node_ratio']:7.1f}x   "
          f"matched {s['gt_matched']}/{s['n_gt']} GT nodes")
    print(f"  edges  TP={s['TP']:4d}  FN={s['FN']:4d}   FP(all)={s['fp_all']:6d}  FP(matched)={s['fp_matched']:4d}")
    print(f"  EDGE JACCARD   lenient(fp=matched)={s['edge_jac_matched']:.4f}   "
          f"harsh(fp=all)={s['edge_jac_all']:.4f}")
    print(f"  divisions gt={s['gt_div']}  TP={s['div_TP']}  FP={s['div_FP']}  FN={s['div_FN']}  "
          f"div_jac={s['div_jac']:.4f}")


def main(argv):
    ids = [a for a in argv if not a.startswith("-")] or ["6bba_12665c0e"]
    agg = defaultdict(float)
    for arg in ids:
        ds, zpath, gpath, split = B.resolve(arg, split="train")
        if not os.path.isdir(gpath):
            print(f"skip {ds}: no GT geff at {gpath}"); continue
        print(f"[{ds}] detect+link...", flush=True)
        nodes, edges = B.track_dataset(zpath)
        gt_nodes, gt_edges = load_geff(gpath)
        s = score(nodes, edges, gt_nodes, gt_edges)
        print_row(ds, s)
        for k in ("edge_jac_matched", "edge_jac_all", "div_jac"):
            agg[k] += s[k]
    n = len(ids)
    print(f"\n=== MEAN over {n} datasets ===")
    print(f"  edge_jac  lenient={agg['edge_jac_matched']/n:.4f}   harsh={agg['edge_jac_all']/n:.4f}")
    print(f"  div_jac   {agg['div_jac']/n:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
