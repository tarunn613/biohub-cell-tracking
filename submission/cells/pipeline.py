# =====================================================================
# biohub cell-tracking — GENERATING submission notebook (Cellpose + motile)
# Paste this into a Kaggle Notebook cell. Reads the competition test folder
# at runtime and GENERATES submission.csv (required for this rerun comp).
#
# ROBUSTNESS (this version):
#   * CHECKPOINTS to /kaggle/working/ckpt — persists across Kaggle sessions.
#     Re-running the cell RESUMES: finished datasets are skipped, and a dataset
#     interrupted mid-detection resumes from the last saved frame.
#   * motile can't run on GPU (its ILP solver is CPU-only). To keep runtime BOUNDED
#     on large/dense datasets we solve it in overlapping ~WINDOW_CORE-frame WINDOWS
#     (each a small ILP solved to optimality) and stitch; LAP fallback if it errors.
#   * Dual-GPU: 2×T4 -> datasets split across both GPUs, run in parallel.
#
# ==> To avoid Kaggle killing the session on inactivity: use SAVE & RUN ALL
#     (batch/commit mode) — it runs headless up to ~9h and won't idle-out.
# =====================================================================
import os, json, glob
from threading import Thread
import numpy as np
import pandas as pd
import networkx as nx
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import blosc2                       # preinstalled on Kaggle; reads zarr chunks w/o the zarr lib
import torch

TEST_DIR = '/kaggle/input/competitions/biohub-cell-tracking-during-development/test'
CKPT_DIR = '/kaggle/working/ckpt'
os.makedirs(CKPT_DIR, exist_ok=True)

SCALE         = np.array([1.625, 0.40625, 0.40625])   # z,y,x µm/voxel
DS            = 2      # XY downsample for Cellpose (matches our 0.865 run)
STITCH        = 0.5
BATCH         = 16
GATE1         = 15.0   # µm frame-to-frame linking gate
NODE_REWARD   = 8.0    # low reward => motile prunes doublet/noise detections
APPEAR        = 15.0
MAX_NEIGHBORS = 6      # cap candidate links per node -> bounds ILP size (keeps solve tractable)
WINDOW_CORE   = 20     # motile solves this many frames per window (the linking decisions it "owns")
WINDOW_PAD    = 5      # context frames added on EACH side -> correct appear/disappear at seams
SOLVE_THREADS = 2      # ILP CPU threads per solve (2 GPUs x 2 = 4 vCPUs on Kaggle)
CKPT_EVERY    = 5      # save detection progress every N frames
WEIGHTS = os.environ.get("CPSAM_WEIGHTS") or None   # offline weights file, else None

# ---- one Cellpose model per GPU ----
from cellpose import models as cp_models

NUM_GPUS = torch.cuda.device_count()
print(f"GPUs available: {NUM_GPUS}")
gpu_models = {}
for gid in range(max(NUM_GPUS, 1)):
    dev = torch.device(f'cuda:{gid}') if NUM_GPUS > 0 else torch.device('cpu')
    gpu_models[gid] = cp_models.CellposeModel(gpu=(NUM_GPUS > 0), device=dev, pretrained_model=WEIGHTS) \
                      if WEIGHTS else cp_models.CellposeModel(gpu=(NUM_GPUS > 0), device=dev)
    print(f"  model[{gid}] device: {gpu_models[gid].device}")

# ---- motile (optional; LAP fallback keeps the submission valid) ----
try:
    import motile
    from motile.costs import EdgeDistance, Appear, Disappear, NodeSelection
    from motile.constraints import MaxParents, MaxChildren
    HAVE_MOTILE = True
except Exception as e:
    print("motile unavailable -> LAP fallback:", repr(e))
    HAVE_MOTILE = False
from scipy.optimize import linear_sum_assignment   # always imported (LAP fallback)


def read_volume(zarr_path, t, shape, dtype):
    """Read one timepoint (chunk = [1,Z,Y,X]) directly via blosc2 — offline-safe."""
    cp = os.path.join(zarr_path, '0', 'c', str(t), '0', '0', '0')
    with open(cp, 'rb') as f:
        raw = f.read()
    return np.frombuffer(blosc2.decompress(raw), dtype=dtype).reshape(shape[1:])  # (Z,Y,X)


def detect(ds, zarr_path, shape, dtype, mdl, gpu_id):
    """Cellpose detection with per-frame checkpointing (resumable)."""
    T = shape[0]
    det_path = os.path.join(CKPT_DIR, f'{ds}_detect.npz')
    if os.path.exists(det_path):
        d = np.load(det_path)
        tt, zz, yy, xx = list(d['t']), list(d['z']), list(d['y']), list(d['x'])
        start_t = int(d['next_t'])
        if start_t >= T:
            print(f"[GPU{gpu_id}] {ds}: detection complete from checkpoint ({len(tt)} dets)")
            return np.array(tt, int), np.array(zz), np.array(yy), np.array(xx)
        print(f"[GPU{gpu_id}] {ds}: resume detection at t={start_t}/{T} ({len(tt)} dets so far)")
    else:
        tt, zz, yy, xx = [], [], [], []
        start_t = 0

    def save(next_t):
        np.savez(det_path, t=np.array(tt, int), z=np.array(zz), y=np.array(yy),
                 x=np.array(xx), next_t=next_t)

    for t in range(start_t, T):
        vol = read_volume(zarr_path, t, shape, dtype)[:, ::DS, ::DS]
        masks, _, _ = mdl.eval(vol, z_axis=0, batch_size=BATCH, do_3D=False, stitch_threshold=STITCH)
        n = int(masks.max())
        if n:
            c = np.array(ndi.center_of_mass(masks > 0, masks, np.arange(1, n + 1)), float)
            zz += list(c[:, 0]); yy += list(c[:, 1] * DS); xx += list(c[:, 2] * DS); tt += [t] * n
        if (t + 1) % CKPT_EVERY == 0 or t == T - 1:
            save(t + 1)
            print(f"[GPU{gpu_id}] {ds}: detect t={t+1}/{T}  ({len(tt)} dets)")
    return np.array(tt, int), np.array(zz), np.array(yy), np.array(xx)


def _candidate_graph(t, pos):
    """Directed candidate graph with per-node out-degree capped at MAX_NEIGHBORS."""
    N = len(t); T = int(t.max()) + 1
    byt = {ti: np.where(t == ti)[0] for ti in range(T)}
    G = nx.DiGraph()
    for i in range(N):
        G.add_node(int(i), t=int(t[i]), pos=[float(v) for v in pos[i]])
    for ti in range(T):
        cur, nb = byt.get(ti, []), byt.get(ti + 1, [])
        if len(cur) == 0 or len(nb) == 0:
            continue
        tree = cKDTree(pos[nb])
        k = min(MAX_NEIGHBORS, len(nb))
        dists, idxs = tree.query(pos[cur], k=k)
        if k == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        for a, i in enumerate(cur):
            for dd, kk in zip(dists[a], idxs[a]):
                if dd <= GATE1:
                    G.add_edge(int(i), int(nb[int(kk)]))
    return G


def _solve_graph(G):
    """Run the motile ILP on candidate graph G -> (selected_nodes, selected_edges)."""
    if G.number_of_nodes() == 0:
        return [], []
    solver = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
    solver.add_cost(NodeSelection(constant=-NODE_REWARD))
    solver.add_cost(EdgeDistance(position_attribute="pos", weight=1.0))
    solver.add_cost(Appear(constant=APPEAR)); solver.add_cost(Disappear(constant=APPEAR))
    solver.add_constraint(MaxParents(1)); solver.add_constraint(MaxChildren(1))
    try:
        solver.solve(num_threads=SOLVE_THREADS)   # NO timeout: each window is small -> solves fast
    except TypeError:
        solver.solve()                            # older motile API
    sub = solver.get_selected_subgraph()
    return list(sub.nodes), [tuple(e) for e in sub.edges]


def link_motile(t, pos):
    """Whole-dataset motile in ONE ILP (only used when a dataset is already small)."""
    return _solve_graph(_candidate_graph(t, pos))


def _candidate_graph_range(t, pos, lo, hi):
    """Candidate graph restricted to frames [lo, hi]; GLOBAL node indices preserved."""
    byt = {ti: np.where(t == ti)[0] for ti in range(lo, hi + 1)}
    G = nx.DiGraph()
    for ti in range(lo, hi + 1):
        for i in byt.get(ti, []):
            G.add_node(int(i), t=int(t[i]), pos=[float(v) for v in pos[i]])
    for ti in range(lo, hi):
        cur, nb = byt.get(ti, []), byt.get(ti + 1, [])
        if len(cur) == 0 or len(nb) == 0:
            continue
        tree = cKDTree(pos[nb])
        k = min(MAX_NEIGHBORS, len(nb))
        dists, idxs = tree.query(pos[cur], k=k)
        if k == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        for a, i in enumerate(cur):
            for dd, kk in zip(dists[a], idxs[a]):
                if dd <= GATE1:
                    G.add_edge(int(i), int(nb[int(kk)]))
    return G


def link_motile_windowed(t, pos, tag=""):
    """Solve motile in overlapping windows and stitch -> runtime BOUNDED by dataset length.

    Each window solves a small ILP to OPTIMALITY (no timeout, real edges), so a huge or
    dense dataset can't blow the Kaggle runtime the way one monolithic ~80k-node solve can.
    A window OWNS the linking decisions for its CORE frames [cs, ce]; WINDOW_PAD context
    frames on each side keep the appear/disappear costs at the seams honest. Cores tile the
    frames with no gaps, so every node and every t->t+1 transition is owned exactly once.
    """
    T = int(t.max()) + 1
    if T <= WINDOW_CORE + WINDOW_PAD:             # already tiny -> one solve is fine
        return link_motile(t, pos)
    kept_nodes, kept_edges = set(), set()
    starts = list(range(0, T, WINDOW_CORE))
    for k, cs in enumerate(starts):
        ce = T - 1 if k == len(starts) - 1 else min(cs + WINDOW_CORE - 1, T - 1)  # core [cs, ce]
        lo, hi = max(0, cs - WINDOW_PAD), min(T - 1, ce + WINDOW_PAD)             # + context pad
        sn, se = _solve_graph(_candidate_graph_range(t, pos, lo, hi))
        for n in sn:                              # own nodes whose frame lies in this core
            if cs <= t[int(n)] <= ce:
                kept_nodes.add(int(n))
        for u, v in se:                           # own transitions leaving a core frame
            if cs <= t[int(u)] <= ce:
                kept_edges.add((int(u), int(v)))
        if len(starts) > 20 and (k % 25 == 0 or k == len(starts) - 1):
            print(f"{tag} motile window {k+1}/{len(starts)} (frames {lo}-{hi})", flush=True)
    kept_edges = {(u, v) for u, v in kept_edges if u in kept_nodes and v in kept_nodes}
    return sorted(kept_nodes), sorted(kept_edges)


def link_lap(t, pos):
    """Fallback: gated Hungarian per frame-pair (scipy only). Keeps all nodes (~0.736)."""
    N = len(t); T = int(t.max()) + 1
    byt = {ti: np.where(t == ti)[0] for ti in range(T)}
    edges = []
    for ti in range(T - 1):
        cur, nb = byt.get(ti, []), byt.get(ti + 1, [])
        if len(cur) == 0 or len(nb) == 0:
            continue
        d = np.linalg.norm(pos[cur][:, None] - pos[nb][None, :], axis=2)
        ri, ci = linear_sum_assignment(d)
        for r, c in zip(ri, ci):
            if d[r, c] <= GATE1:
                edges.append((int(cur[r]), int(nb[c])))
    return list(range(N)), edges


folders = sorted(d[:-5] for d in os.listdir(TEST_DIR) if d.endswith('.zarr'))
print("TEST datasets found:", folders)


def process_dataset(ds, gpu_id):
    rows_path = os.path.join(CKPT_DIR, f'{ds}_rows.json')
    if os.path.exists(rows_path):
        print(f"[GPU{gpu_id}] {ds}: DONE (checkpoint) — skipping")
        return
    mdl = gpu_models[gpu_id]
    zp = os.path.join(TEST_DIR, ds + '.zarr')
    meta = json.load(open(os.path.join(zp, '0', 'zarr.json')))
    shape = tuple(meta['shape']); dtype = np.dtype(meta['data_type'])

    t, z, y, x = detect(ds, zp, shape, dtype, mdl, gpu_id)
    if len(t) == 0:
        json.dump([], open(rows_path, 'w'))
        print(f"[GPU{gpu_id}] {ds}: 0 detections"); return

    pos = np.stack([z, y, x], 1) * SCALE
    if HAVE_MOTILE:
        try:
            sel_nodes, sel_edges = link_motile_windowed(t, pos, tag=f"[GPU{gpu_id}] {ds}")
            how = "motile-win"
            if len(sel_edges) == 0 and len(t) > 1:      # empty solve -> use LAP instead
                raise RuntimeError("motile returned no edges")
        except Exception as e:
            print(f"[GPU{gpu_id}] {ds}: motile failed ({e!r}) -> LAP")
            sel_nodes, sel_edges = link_lap(t, pos); how = "LAP-fallback"
    else:
        sel_nodes, sel_edges = link_lap(t, pos); how = "LAP"

    remap = {int(n): k + 1 for k, n in enumerate(sel_nodes)}
    rows = []
    for n in sel_nodes:
        i = int(n)
        rows.append(dict(dataset=ds, row_type='node', node_id=remap[i], t=int(t[i]),
                         z=int(round(z[i])), y=int(round(y[i])), x=int(round(x[i])),
                         source_id=-1, target_id=-1))
    for u, v in sel_edges:
        rows.append(dict(dataset=ds, row_type='edge', node_id=-1, t=-1, z=-1, y=-1, x=-1,
                         source_id=remap[int(u)], target_id=remap[int(v)]))
    json.dump(rows, open(rows_path, 'w'))              # checkpoint the finished dataset
    print(f"[GPU{gpu_id}] {ds}: {len(sel_nodes)} nodes, {len(sel_edges)} edges  ({how})")


if NUM_GPUS >= 2:
    gpu0_ds, gpu1_ds = folders[0::2], folders[1::2]
    print(f"Dual-GPU split — GPU0: {gpu0_ds}  GPU1: {gpu1_ds}")

    def run_gpu(gpu_id, ds_list):
        for ds in ds_list:
            process_dataset(ds, gpu_id)

    th = [Thread(target=run_gpu, args=(0, gpu0_ds)), Thread(target=run_gpu, args=(1, gpu1_ds))]
    for x in th: x.start()
    for x in th: x.join()
else:
    for ds in folders:
        process_dataset(ds, 0)

# ---- assemble from checkpoint files (works even on a pure-resume run) ----
all_rows = []
for ds in folders:
    rp = os.path.join(CKPT_DIR, f'{ds}_rows.json')
    if os.path.exists(rp):
        all_rows.extend(json.load(open(rp)))
    else:
        print(f"WARNING: {ds} has no rows checkpoint — missing from submission")

sub = pd.DataFrame(all_rows, columns=['dataset', 'row_type', 'node_id', 't', 'z', 'y', 'x',
                                      'source_id', 'target_id'])
sub.index.name = 'id'
sub.to_csv('/kaggle/working/submission.csv')     # index -> the `id` column, like the starter
print("wrote submission.csv:", len(sub), "rows")
