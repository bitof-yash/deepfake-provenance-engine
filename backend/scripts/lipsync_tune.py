"""Capture lip-sync inputs once, then compare lag/aggregation variants offline."""
import json, pathlib, random, os, pickle
os.environ["DFPE_EMBED"] = "0"; os.environ["DFPE_VIDEO"] = "0"
import numpy as np
from sklearn.metrics import roc_auc_score
from app import pipeline, config

H = pathlib.Path.home(); CACHE = H / "lavdf_big" / "lipsync_cache.pkl"; N = 60
CATS = ("real", "fake_audio", "fake_video", "fake_av")

if CACHE.exists():
    data = pickle.load(open(CACHE, "rb"))
else:
    cap = {}; orig = pipeline.lipsync.analyze
    def spy(m, e, n):
        cap["m"], cap["e"], cap["n"] = np.asarray(m, float), np.asarray(e, float), n
        return orig(m, e, n)
    pipeline.lipsync.analyze = spy
    subset = [e for e in json.load(open(H / "lavdf_big" / "subset.json")) if e["split"] == "test"]
    random.seed(0); data = []
    for cat in CATS:
        pool = [e for e in subset if e["category"] == cat]; random.shuffle(pool)
        for e in pool[:N]:
            p = H / "lavdf_big" / "LAV-DF" / "test" / (pathlib.Path(e["file"]).stem + ".mp4")
            if not p.exists():
                continue
            cap.clear()
            try:
                pipeline.analyze_file(str(p), p.name)
            except Exception as ex:
                print("skip", p.name, ex); continue
            if "m" in cap:
                data.append((cat, cap["m"], cap["e"], cap["n"]))
        print(cat, "captured", flush=True)
    pickle.dump(data, open(CACHE, "wb"))

def zs(x):
    s = x.std()
    return None if s < 1e-8 else (x - x.mean()) / s

def win_scores(m, e, n_win, lag_s):
    fps = config.FRAME_FPS
    spw = int(round(config.WINDOW_SECONDS * fps))
    half = int(round(config.LIPSYNC_CONTEXT_SECONDS * fps / 2))
    L = int(round(lag_s * fps))
    n = min(len(m), len(e)); m, e = m[:n], e[:n]
    out = []
    for w in range(n_win):
        c = int((w + 0.5) * spw); a, b = max(0, c - half), min(n, c + half)
        if b - a < 10:
            continue
        x, y = zs(m[a:b]), zs(e[a:b])
        if x is None or y is None:
            continue
        best = -1.0
        for s in range(-L, L + 1):
            u, v = (x[s:], y[:len(y) - s]) if s >= 0 else (x[:s], y[-s:])
            if len(u) > 5:
                best = max(best, float(np.mean(u * v)))
        out.append(float(np.clip((0.3 - best) / 0.6, 0, 1)))
    return out

AGG = {"mean": np.mean, "max": np.max,
       "top20": lambda s: np.sort(s)[::-1][:max(1, int(np.ceil(0.2 * len(s))))].mean()}
cats = np.array([d[0] for d in data])
print(f"{len(data)} clips cached\n")
print(f"{'lag':>5} {'agg':>6} | {'fake_audio':>10} {'fake_video':>10} {'fake_av':>8} {'ALL':>6}")
for lag in (0.0, 0.2, 0.4):
    ws = [win_scores(m, e, n, lag) for _, m, e, n in data]
    for an, af in AGG.items():
        sc = np.array([af(w) if w else np.nan for w in ws]); has = ~np.isnan(sc)
        res = []
        for c in ("fake_audio", "fake_video", "fake_av", "ALL"):
            msk = has & ((cats != "real") if c == "ALL" else ((cats == c) | (cats == "real")))
            y = (cats[msk] != "real").astype(int)
            res.append(roc_auc_score(y, sc[msk]))
        print(f"{lag:5.1f} {an:>6} | {res[0]:10.3f} {res[1]:10.3f} {res[2]:8.3f} {res[3]:6.3f}")
