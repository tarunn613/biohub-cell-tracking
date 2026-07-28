# =====================================================================
# biohub cell-tracking — FAST generating submission (DoG peaks + motile)
# Paste this as the LAST cell of the Kaggle notebook. Reads the competition
# test folder at runtime and GENERATES submission.csv (required for the rerun comp).
#
# WHY this version:
#   * DETECTION = classical Difference-of-Gaussians blobs + peak_local_max
#     (pure scipy/skimage, NO cellpose, NO GPU, NO 1.2GB weights). Seconds/dataset.
#   * LINKING   = motile, solved in overlapping WINDOWS so runtime is BOUNDED.
#     If motile isn't installed (offline), it falls back to LAP (scipy) so the
#     submission is STILL valid — the notebook can't fail to produce a CSV.
#   * CHECKPOINTS to <working>/ckpt so a re-run resumes finished datasets/frames.
#
# Deps: numpy, scipy, scikit-image, blosc2, networkx, pandas  (all preinstalled
#       on Kaggle). motile is OPTIONAL (installed by the deps cell above).
# =====================================================================
import os, json, glob, traceback
import numpy as np
import pandas as pd
import networkx as nx
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
import blosc2                     # preinstalled on Kaggle; reads zarr chunks w/o the zarr lib

# ---- locate paths (env overrides let this run locally too) ----
def _find_test_dir():
    env = os.environ.get("BIOHUB_TEST_DIR", "").strip()
    if env:
        return env
    for c in ("/kaggle/input/competitions/biohub-cell-tracking-during-development/test",
              "/kaggle/input/biohub-cell-tracking-during-development/test"):
        if os.path.isdir(c):
            return c
    for depth in range(1, 6):                                  # else: any 'test' dir with .zarr
        for d in sorted(glob.glob("/kaggle/input/" + "*/" * depth + "test")):
            try:
                if os.path.isdir(d) and any(n.endswith(".zarr") for n in os.listdir(d)):
                    return d
            except OSError:
                pass
    raise FileNotFoundError("no test dir with .zarr found under /kaggle/input")

TEST_DIR = _find_test_dir()
WORKING  = os.environ.get("BIOHUB_WORKING") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
CKPT_DIR = os.path.join(WORKING, "ckpt"); os.makedirs(CKPT_DIR, exist_ok=True)
print("TEST_DIR:", TEST_DIR, "| WORKING:", WORKING)

DEFAULT_SCALE = np.array([1.625, 0.40625, 0.40625])   # z,y,x µm/voxel (fallback if metadata missing)

# ---- detection (DoG blobs) params ----
DS       = int(os.environ.get("BIOHUB_DS", 4))            # XY mean-pool downsample for detection
SIGMAS   = (1.0, 1.8, 3.0)
K        = 1.6        # DoG sigma ratio
THR_PCT  = float(os.environ.get("BIOHUB_THR_PCT", 90.0))  # percentile threshold on +DoG response (lower=more recall)
NMS_UM   = float(os.environ.get("BIOHUB_NMS_UM", 4.0))    # non-max suppression radius (µm)
MAX_DET  = int(os.environ.get("BIOHUB_MAX_DET", 4000))    # cap detections per frame

# ---- linking (motile, windowed) params ----
GATE1         = 15.0  # µm frame-to-frame candidate gate
NODE_REWARD   = 8.0   # low reward => motile prunes spurious detections
APPEAR        = 15.0
MAX_NEIGHBORS = 6     # cap candidate links per node -> bounds ILP size
WINDOW_CORE   = 20    # motile solves this many frames per window (decisions it "owns")
WINDOW_PAD    = 5     # context frames each side -> correct appear/disappear at seams
SOLVE_THREADS = 4     # ILP CPU threads (Kaggle CPU has ~4 vCPUs)
CKPT_EVERY    = 20    # save detection progress every N frames

# ---- division model (3D CNN P(divide) -> motile Split cost); OPTIONAL, safe-off ----
NO_DIV     = bool(os.environ.get("BIOHUB_NO_DIV"))            # kill switch -> exactly the no-division pipeline
DIV_MODEL  = os.environ.get("BIOHUB_DIV_MODEL")              # explicit path to div_cnn.pt (else auto-search)
DIV_W      = float(os.environ.get("BIOHUB_DIV_W", "25.0"))   # Split reward slope (higher P => cheaper split)
DIV_C      = float(os.environ.get("BIOHUB_DIV_C", "15.0"))   # Split base cost (P=0 => this; must exceed appear-savings)
DIV_MIN_P  = float(os.environ.get("BIOHUB_DIV_MINP", "0.5")) # hard floor: only P>=this may split (attr 0 otherwise)
DIV_SEPMIN = float(os.environ.get("BIOHUB_DIV_SEPMIN", "3.0"))   # daughter-pair separation band (µm) — excludes
DIV_SEPMAX = float(os.environ.get("BIOHUB_DIV_SEPMAX", "14.0"))  #   over-seg doublets (~1-2µm) & implausibly-far pairs
DCZ, DCY, DCX = 16, 64, 64                                   # crop (Z,Y,X) — MUST match the trainer

# ---- motile is OPTIONAL; LAP fallback keeps the submission valid either way ----
try:
    import motile
    from motile.costs import EdgeDistance, Appear, Disappear, NodeSelection, Split
    from motile.constraints import MaxParents, MaxChildren
    HAVE_MOTILE = True
    print("linking backend: windowed motile")
except Exception as e:
    HAVE_MOTILE = False
    print("linking backend: LAP (motile unavailable ->", repr(e), ")")
if os.environ.get("BIOHUB_FORCE_LAP"):            # force fast scipy linking (bounds rerun time)
    HAVE_MOTILE = False
    print("linking backend: LAP (forced via BIOHUB_FORCE_LAP)")

# ---- division CNN (torch is preinstalled on Kaggle; fully offline-safe) ----
HAVE_DIV = False
_divnet = None
if not NO_DIV and HAVE_MOTILE:                    # divisions need motile's Split (LAP can't split)
    try:
        import torch
        import torch.nn as _tnn

        class Div3DCNN(_tnn.Module):              # architecture MUST match kaggle_train_div_cnn.py
            def __init__(self, ch=(16, 32, 64)):
                super().__init__()
                c0 = 3; blocks = []
                for c in ch:
                    blocks += [_tnn.Conv3d(c0, c, 3, padding=1), _tnn.BatchNorm3d(c),
                               _tnn.ReLU(inplace=True), _tnn.MaxPool3d(2)]; c0 = c
                self.features = _tnn.Sequential(*blocks)
                self.head = _tnn.Sequential(_tnn.AdaptiveAvgPool3d(1), _tnn.Flatten(),
                                            _tnn.Dropout(0.3), _tnn.Linear(c0, 1))
            def forward(self, x):
                return self.head(self.features(x)).squeeze(1)

        def _find_div_model():
            if DIV_MODEL and os.path.exists(DIV_MODEL):
                return DIV_MODEL
            for pat in ("/kaggle/input/*/div_cnn.pt", "/kaggle/input/*/*/div_cnn.pt",
                        os.path.join(WORKING, "div_cnn.pt"), "division/**/div_cnn*.pt"):
                hits = sorted(glob.glob(pat, recursive=True))
                if hits:
                    return hits[0]
            return None

        _mp = _find_div_model()
        if _mp:
            _divnet = Div3DCNN()
            try:
                _sd = torch.load(_mp, map_location="cpu", weights_only=True)
            except TypeError:
                _sd = torch.load(_mp, map_location="cpu")
            _divnet.load_state_dict(_sd); _divnet.eval()
            torch.set_num_threads(SOLVE_THREADS)
            HAVE_DIV = True
            print(f"division: model loaded ({_mp}) -> MaxChildren(2)+Split")
        else:
            print("division: no div_cnn.pt found -> MaxChildren(1) (no divisions)")
    except Exception as e:
        print("division: disabled (", repr(e), ")")
elif NO_DIV:
    print("division: OFF (BIOHUB_NO_DIV)")


# ===================== reading =====================
def read_meta(zp):
    meta = json.load(open(os.path.join(zp, "0", "zarr.json")))
    return tuple(meta["shape"]), np.dtype(meta["data_type"])


def read_scale(zp):
    """Per-dataset µm/voxel from OME metadata; fall back to DEFAULT_SCALE."""
    try:
        meta = json.load(open(os.path.join(zp, "zarr.json")))
        attrs = meta.get("attributes", meta)
        attrs = attrs.get("ome", attrs)
        scale = None
        for tr in attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]:
            if tr.get("type") == "scale":
                scale = tr["scale"]; break
        if scale and len(scale) >= 3:
            return np.array(scale[-3:], float)          # last 3 = z,y,x (drop t)
    except Exception:
        pass
    return DEFAULT_SCALE.copy()


def read_volume(zp, t, shape, dtype):
    """Read one timepoint (chunk = [1,Z,Y,X]) directly via blosc2 — offline-safe."""
    cp = os.path.join(zp, "0", "c", str(t), "0", "0", "0")
    with open(cp, "rb") as f:
        raw = f.read()
    try:
        buf = blosc2.decompress(raw)
    except Exception:
        buf = raw
    return np.frombuffer(buf, dtype=dtype).reshape(shape[1:]).astype(np.float32)   # (Z,Y,X)


# ===================== division scoring (3D CNN P(divide)) =====================
def _crop3d(vol, z, y, x):
    """Full-res (DCZ,DCY,DCX) crop centered at voxel (z,y,x), zero-padded — matches the trainer."""
    Z, Y, X = vol.shape
    out = np.zeros((DCZ, DCY, DCX), np.float32)
    def ax(c, C, S):
        lo = int(round(c)) - C // 2; hi = lo + C
        s0, s1 = max(lo, 0), min(hi, S)
        return slice(s0, s1), slice(s0 - lo, s0 - lo + (s1 - s0))
    sz, dz = ax(z, DCZ, Z); sy, dy = ax(y, DCY, Y); sx, dx = ax(x, DCX, X)
    out[dz, dy, dx] = vol[sz, sy, sx]
    return out


def _div_scores(zp, shape, dtype, t, z, y, x, cand):
    """P(divide) for candidate parent indices `cand`. Reads full-res [t-1,t,t+1] frames with a
    rolling 3-frame cache, per-frame p99.5 norm, batched CPU inference. Returns {idx: P} for ALL
    candidates (DIV_MIN_P is applied later at link time, so the checkpoint is threshold-independent)."""
    import torch
    T = shape[0]
    order = list(np.asarray(cand)[np.argsort(t[cand])])         # ascending frame -> rolling cache
    fc = {}
    def frame(tt):
        tt = min(max(int(tt), 0), T - 1)
        if tt not in fc:
            v = read_volume(zp, tt, shape, dtype)
            fc[tt] = (v, max(float(np.percentile(v, 99.5)), 1.0))
            for old in [k for k in fc if k < tt - 2]:
                del fc[old]
        return fc[tt]
    scores = {}
    buf, bidx = [], []
    def flush():
        if not buf:
            return
        with torch.no_grad():
            p = torch.sigmoid(_divnet(torch.from_numpy(np.stack(buf)).float())).numpy()
        for i, pp in zip(bidx, np.atleast_1d(p)):
            scores[int(i)] = float(pp)                  # store ALL candidate P; MIN_P applied at link time
        buf.clear(); bidx.clear()
    for i in order:
        ti = int(t[i]); st = []
        for tt in (ti - 1, ti, ti + 1):
            v, s = frame(tt); st.append(_crop3d(v, z[i], y[i], x[i]) / s)
        buf.append(np.stack(st, 0).astype(np.float32)); bidx.append(int(i))
        if len(buf) >= 64:
            flush()
    flush()
    return scores


def _division_candidates(t, pos):
    """Parent node-indices with >=2 next-frame candidate children AND a daughter pair separated by
    [DIV_SEPMIN, DIV_SEPMAX] µm — bounds CNN calls to geometrically plausible splits."""
    T = int(t.max()) + 1
    byt = {ti: np.where(t == ti)[0] for ti in range(T)}
    out = []
    for ti in range(T - 1):
        cur, nb = byt.get(ti, []), byt.get(ti + 1, [])
        if len(cur) == 0 or len(nb) < 2:
            continue
        tree = cKDTree(pos[nb])
        for i in cur:
            js = tree.query_ball_point(pos[i], GATE1)
            if len(js) < 2:
                continue
            P = pos[nb][js]
            d = np.linalg.norm(P[:, None] - P[None, :], axis=2)
            seps = d[np.triu_indices(len(P), 1)]
            if np.any((seps >= DIV_SEPMIN) & (seps <= DIV_SEPMAX)):
                out.append(int(i))
    return np.array(out, dtype=int)


def _compute_div_scores(ds, zp, shape, dtype, t, z, y, x, pos):
    """Candidate-gated P(divide) with a per-dataset checkpoint that stores ALL candidate P
    (threshold-independent); DIV_MIN_P is applied here at link time. Returns {node_idx: P>=DIV_MIN_P}."""
    dp = os.path.join(CKPT_DIR, f"{ds}_div.npz")
    if os.path.exists(dp):
        d = np.load(dp)
        allp = {int(i): float(p) for i, p in zip(d["idx"], d["p"])}
        n_ok = sum(v >= DIV_MIN_P for v in allp.values())
        print(f"  {ds}: div scores from checkpoint ({len(allp)} scored, {n_ok} >= {DIV_MIN_P})")
        return {i: p for i, p in allp.items() if p >= DIV_MIN_P}
    cand = _division_candidates(t, pos)
    print(f"  {ds}: {len(cand)} division-candidate nodes -> scoring", flush=True)
    scores = _div_scores(zp, shape, dtype, t, z, y, x, cand) if len(cand) else {}
    idx = np.array(sorted(scores), dtype=int)
    p = np.array([scores[int(i)] for i in idx], dtype=np.float32)
    np.savez(dp, idx=idx, p=p)                          # checkpoint = ALL candidate P (MIN_P-independent)
    n_ok = sum(v >= DIV_MIN_P for v in scores.values())
    print(f"  {ds}: {n_ok} nodes P>={DIV_MIN_P} (of {len(cand)} candidates)", flush=True)
    return {i: p for i, p in scores.items() if p >= DIV_MIN_P}


# ===================== detection (DoG peaks) =====================
def _iso(vol, f=DS):
    """Mean-pool XY by factor f (Z kept full res)."""
    z, y, x = vol.shape
    y2, x2 = y // f, x // f
    if y2 == 0 or x2 == 0:
        return vol
    return vol[:, :y2 * f, :x2 * f].reshape(z, y2, f, x2, f).mean((2, 4))


def _com_refine(vol, zyx, rz=2, ryx=5):
    """Intensity-weighted centroid in a small window (sub-voxel center, full res)."""
    nz, ny, nx = vol.shape
    z, y, x = (int(round(v)) for v in zyx)
    z0, z1 = max(0, z - rz), min(nz, z + rz + 1)
    y0, y1 = max(0, y - ryx), min(ny, y + ryx + 1)
    x0, x1 = max(0, x - ryx), min(nx, x + ryx + 1)
    p = vol[z0:z1, y0:y1, x0:x1].astype(np.float64)
    w = np.maximum(p - p.min(), 0.0); tot = w.sum()
    if tot < 1e-9:
        return np.asarray(zyx, float)
    gz, gy, gx = np.mgrid[z0:z1, y0:y1, x0:x1]
    return np.array([(gz * w).sum(), (gy * w).sum(), (gx * w).sum()]) / tot


def _nms(coords, scores, scale, r_um=NMS_UM):
    if len(coords) <= 1:
        return coords, scores
    pts = coords * scale
    order = np.argsort(-scores); tree = cKDTree(pts)
    killed = np.zeros(len(coords), bool); keep = []
    for i in order:
        if killed[i]:
            continue
        keep.append(i); killed[tree.query_ball_point(pts[i], r=r_um)] = True
    k = np.array(keep)
    return coords[k], scores[k]


def detect(vol, scale):
    """DoG blob detection -> array of (z,y,x) centers in FULL-res voxel coords."""
    pooled = _iso(vol)
    coords, scores = [], []
    for s in SIGMAS:
        dog = gaussian_filter(pooled, s) - gaussian_filter(pooled, s * K)
        pos = dog[dog > 0]
        if pos.size == 0:
            continue
        thr = np.percentile(pos, THR_PCT)
        pk = peak_local_max(dog, min_distance=2, threshold_abs=thr, exclude_border=False)
        if len(pk) == 0:
            continue
        resp = dog[pk[:, 0], pk[:, 1], pk[:, 2]].astype(float); resp /= max(resp.max(), 1e-6)
        pk = pk.astype(float)
        pk[:, 1] = pk[:, 1] * DS + (DS - 1) / 2                 # map XY back to full res
        pk[:, 2] = pk[:, 2] * DS + (DS - 1) / 2
        coords += list(pk); scores += list(resp)
    if not coords:
        return np.zeros((0, 3))
    coords, scores = np.array(coords), np.array(scores)
    coords, scores = _nms(coords, scores, scale)
    if len(coords) > MAX_DET:
        keep = np.argsort(-scores)[:MAX_DET]; coords = coords[keep]
    if len(coords):
        coords = np.array([_com_refine(vol, c) for c in coords])
    return coords


def detect_dataset(ds, zp, shape, dtype, scale):
    """DoG detection over all frames, with per-frame checkpointing (resumable)."""
    T = shape[0]
    det_path = os.path.join(CKPT_DIR, f"{ds}_detect.npz")
    if os.path.exists(det_path):
        d = np.load(det_path)
        tt, zz, yy, xx = list(d["t"]), list(d["z"]), list(d["y"]), list(d["x"])
        start = int(d["next_t"])
        if start >= T:
            print(f"  {ds}: detection complete from checkpoint ({len(tt)} dets)")
            return np.array(tt, int), np.array(zz), np.array(yy), np.array(xx)
        print(f"  {ds}: resume detect at t={start}/{T} ({len(tt)} dets so far)")
    else:
        tt, zz, yy, xx = [], [], [], []; start = 0

    def save(nt):
        np.savez(det_path, t=np.array(tt, int), z=np.array(zz), y=np.array(yy),
                 x=np.array(xx), next_t=nt)

    for t in range(start, T):
        coords = detect(read_volume(zp, t, shape, dtype), scale)
        n = len(coords)
        if n:
            zz += list(coords[:, 0]); yy += list(coords[:, 1]); xx += list(coords[:, 2]); tt += [t] * n
        if (t + 1) % CKPT_EVERY == 0 or t == T - 1:
            save(t + 1)
            print(f"  {ds}: detect t={t+1}/{T}  ({len(tt)} dets)", flush=True)
    return np.array(tt, int), np.array(zz), np.array(yy), np.array(xx)


# ===================== linking =====================
def _candidate_graph_range(t, pos, lo, hi, div_score=None):
    """Candidate graph restricted to frames [lo, hi]; GLOBAL node indices preserved.
    Every node carries a `div_score` attr (0.0 unless CNN-confident) for motile's Split cost."""
    byt = {ti: np.where(t == ti)[0] for ti in range(lo, hi + 1)}
    G = nx.DiGraph()
    for ti in range(lo, hi + 1):
        for i in byt.get(ti, []):
            ds_i = float(div_score.get(int(i), 0.0)) if div_score else 0.0
            G.add_node(int(i), t=int(t[i]), pos=[float(v) for v in pos[i]], div_score=ds_i)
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


def _solve_graph(G, use_div=False):
    """Run the motile ILP on candidate graph G -> (selected_nodes, selected_edges).
    use_div=True allows divisions, gated by the per-node div_score via a Split cost."""
    if G.number_of_nodes() == 0:
        return [], []
    solver = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
    solver.add_cost(NodeSelection(constant=-NODE_REWARD))
    solver.add_cost(EdgeDistance(position_attribute="pos", weight=1.0))
    solver.add_cost(Appear(constant=APPEAR)); solver.add_cost(Disappear(constant=APPEAR))
    solver.add_constraint(MaxParents(1))
    if use_div:                                        # split cost = -DIV_W*P + DIV_C
        solver.add_cost(Split(weight=-DIV_W, attribute="div_score", constant=DIV_C))
        solver.add_constraint(MaxChildren(2))          # divisions allowed; Split cost gates them
    else:
        solver.add_constraint(MaxChildren(1))          # no divisions (default / today's behavior)
    try:
        solver.solve(num_threads=SOLVE_THREADS)   # NO timeout: each window is small -> solves fast
    except TypeError:
        solver.solve()
    sub = solver.get_selected_subgraph()
    return list(sub.nodes), [tuple(e) for e in sub.edges]


def link_motile_windowed(t, pos, div_score=None, tag=""):
    """Solve motile in overlapping windows and stitch -> runtime BOUNDED by #frames."""
    use_div = bool(div_score)
    T = int(t.max()) + 1
    if T <= WINDOW_CORE + WINDOW_PAD:
        return _solve_graph(_candidate_graph_range(t, pos, 0, T - 1, div_score), use_div)
    kept_nodes, kept_edges = set(), set()
    starts = list(range(0, T, WINDOW_CORE))
    for k, cs in enumerate(starts):
        ce = T - 1 if k == len(starts) - 1 else min(cs + WINDOW_CORE - 1, T - 1)   # core [cs, ce]
        lo, hi = max(0, cs - WINDOW_PAD), min(T - 1, ce + WINDOW_PAD)              # + context pad
        sn, se = _solve_graph(_candidate_graph_range(t, pos, lo, hi, div_score), use_div)
        for n in sn:
            if cs <= t[int(n)] <= ce:
                kept_nodes.add(int(n))
        for u, v in se:
            if cs <= t[int(u)] <= ce:
                kept_edges.add((int(u), int(v)))
        if len(starts) > 20 and (k % 25 == 0 or k == len(starts) - 1):
            print(f"  {tag} motile window {k+1}/{len(starts)} (frames {lo}-{hi})", flush=True)
    kept_edges = {(u, v) for u, v in kept_edges if u in kept_nodes and v in kept_nodes}
    return sorted(kept_nodes), sorted(kept_edges)


def link_lap(t, pos):
    """Fallback: gated Hungarian per frame-pair (scipy only). Keeps nodes that link."""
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
    used = {u for u, _ in edges} | {v for _, v in edges}
    nodes = sorted(used) if used else list(range(N))
    return nodes, edges


# ===================== per-dataset driver =====================
def process_dataset(ds):
    rows_path = os.path.join(CKPT_DIR, f"{ds}_rows.json")
    if os.path.exists(rows_path):
        print(f"{ds}: DONE (checkpoint) — skipping")
        return
    zp = os.path.join(TEST_DIR, ds + ".zarr")
    shape, dtype = read_meta(zp)
    scale = read_scale(zp)
    t, z, y, x = detect_dataset(ds, zp, shape, dtype, scale)

    if len(t) == 0:                                    # emit one center node so the ds isn't missing
        nz, ny, nx = shape[1], shape[2], shape[3]
        rows = [dict(dataset=ds, row_type="node", node_id=1, t=0,
                     z=nz // 2, y=ny // 2, x=nx // 2, source_id=-1, target_id=-1)]
        json.dump(rows, open(rows_path, "w"))
        print(f"{ds}: 0 detections -> 1 placeholder node")
        return

    pos = np.stack([z, y, x], 1) * scale

    div_score = None                                   # per-node P(divide) for CNN-confident splits
    if HAVE_MOTILE and HAVE_DIV and len(t) > 1:
        try:
            div_score = _compute_div_scores(ds, zp, shape, dtype, t, z, y, x, pos)
        except Exception as e:
            print(f"{ds}: division scoring failed ({e!r}) -> no divisions")
            div_score = None

    if HAVE_MOTILE:
        try:
            sel_nodes, sel_edges = link_motile_windowed(t, pos, div_score, tag=ds)
            how = "motile-win" + ("+div" if div_score else "")
            if len(sel_edges) == 0 and len(t) > 1:
                raise RuntimeError("motile returned no edges")
        except Exception as e:
            print(f"{ds}: motile failed ({e!r}) -> LAP")
            sel_nodes, sel_edges = link_lap(t, pos); how = "LAP-fallback"
    else:
        sel_nodes, sel_edges = link_lap(t, pos); how = "LAP"

    if not sel_nodes:                                  # never emit an empty dataset
        sel_nodes, sel_edges = [0], []

    remap = {int(n): k + 1 for k, n in enumerate(sel_nodes)}
    rows = []
    for n in sel_nodes:
        i = int(n)
        rows.append(dict(dataset=ds, row_type="node", node_id=remap[i], t=int(t[i]),
                         z=int(round(z[i])), y=int(round(y[i])), x=int(round(x[i])),
                         source_id=-1, target_id=-1))
    for u, v in sel_edges:
        rows.append(dict(dataset=ds, row_type="edge", node_id=-1, t=-1, z=-1, y=-1, x=-1,
                         source_id=remap[int(u)], target_id=remap[int(v)]))
    json.dump(rows, open(rows_path, "w"))
    print(f"{ds}: {len(sel_nodes)} nodes, {len(sel_edges)} edges  ({how})", flush=True)


# ===================== run all datasets =====================
# Guarded so `import peaks_pipeline` (local sweeps/tests) loads the funcs without running.
# A pasted Kaggle notebook cell executes with __name__ == "__main__", so this still runs there.
if __name__ == "__main__":
    folders = sorted(d[:-5] for d in os.listdir(TEST_DIR) if d.endswith(".zarr"))
    print("TEST datasets found:", folders)

    for ds in folders:
        try:
            process_dataset(ds)
        except Exception:
            traceback.print_exc()
            rp = os.path.join(CKPT_DIR, f"{ds}_rows.json")   # keep going; don't lose the whole run
            if not os.path.exists(rp):
                json.dump([], open(rp, "w"))

    # ---- assemble submission.csv from checkpoints ----
    all_rows = []
    for ds in folders:
        rp = os.path.join(CKPT_DIR, f"{ds}_rows.json")
        if os.path.exists(rp):
            all_rows.extend(json.load(open(rp)))
        else:
            print(f"WARNING: {ds} has no rows checkpoint — missing from submission")

    sub = pd.DataFrame(all_rows, columns=["dataset", "row_type", "node_id", "t", "z", "y", "x",
                                          "source_id", "target_id"])
    sub.index.name = "id"
    out_path = os.path.join(WORKING, "submission.csv")
    sub.to_csv(out_path)
    print("wrote", out_path, ":", len(sub), "rows")
