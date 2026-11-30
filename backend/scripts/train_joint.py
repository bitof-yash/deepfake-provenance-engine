"""Retrain audio / video / both on LAV-DF train + FakeAVCeleb speaker-half A; test on LAV-DF test + FakeAV half B."""
import json, math, pathlib, zlib
import numpy as np, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = pathlib.Path.home(); T = H / "lavdf_transfer"; E = H / "lavdf_big" / "emb"
rng = np.random.default_rng(0)
CAP = 100000  # max training windows per source

def overlap(a0, a1, ps):
    return sum(max(0.0, min(a1, p1) - max(a0, p0)) for p0, p1 in ps)

def lavdf(split):
    out = []
    for e in json.load(open(H / "lavdf_big" / "subset.json")):
        if e["split"] != split:
            continue
        f = E / split / (pathlib.Path(e["file"]).stem + ".npz")
        if not f.exists():
            continue
        d = np.load(f); a, v = d["a"].astype(np.float32), d["v"].astype(np.float32)
        if len(a) != len(v) or len(a) == 0:
            continue
        w = float(d["window"]); gt = [tuple(x) for x in e["fake_periods"]]
        y = np.array([int(overlap(i * w, (i + 1) * w, gt) >= 0.5 * w) for i in range(len(a))])
        out.append(dict(a=a, v=v, y=y, clip=int(e["category"] != "real"), spk=None, cat=e["category"]))
    return out

def fakeav():
    out = []
    for r in json.load(open(T / "fakeav_manifest.json")):
        f = T / "fakeav_embeddings" / f"{r['key']}.npz"
        if not f.exists():
            continue
        with np.load(f) as d:
            a, v, has = np.asarray(d["a"], np.float32), np.asarray(d["v"], np.float32), bool(np.asarray(d["has_audio"]).item())
        if not has or a.ndim != 2 or len(a) == 0 or len(a) != len(v):
            continue
        t = r["type"].lower().replace("_", "-").replace(" ", "")
        lab = int("fakevideo" in t or "fakeaudio" in t)
        out.append(dict(a=a, v=v, y=np.full(len(a), lab), clip=lab, spk=r["file"].split("/")[-2], cat=None))
    return out

def X(clips, mod):
    k = {"audio": ("a",), "video": ("v",), "both": ("a", "v")}[mod]
    return np.concatenate([np.concatenate([c[x] for x in k], axis=1) for c in clips])

def sub(clips, mod):
    x, y = X(clips, mod), np.concatenate([c["y"] for c in clips])
    if len(x) > CAP:
        i = rng.choice(len(x), CAP, replace=False); x, y = x[i], y[i]
    return x, y

def top20(m, x):
    p = m.predict_proba(x)[:, 1]
    if len(p) >= 3:
        p = np.convolve(p, np.ones(3) / 3, mode="same")
    q = np.sort(p)[::-1]
    return float(q[:max(1, math.ceil(0.2 * len(q)))].mean())

def clip_scores(m, clips, mod):
    k = {"audio": ("a",), "video": ("v",), "both": ("a", "v")}[mod]
    return np.array([top20(m, np.concatenate([c[x] for x in k], axis=1)) for c in clips])

print("loading..."); Ltr, Lte, F = lavdf("train"), lavdf("test"), fakeav()
half = np.array([zlib.crc32(c["spk"].encode()) % 2 for c in F])
FA = [c for c, h in zip(F, half) if h == 0]; FB = [c for c, h in zip(F, half) if h == 1]
print(f"LAV-DF train {len(Ltr)} test {len(Lte)} | FakeAV half A {len(FA)} half B {len(FB)}")
yL = np.array([c["clip"] for c in Lte]); yB = np.array([c["clip"] for c in FB]); spkB = np.array([c["spk"] for c in FB])

def boot(s, y, spk, n=200):
    u = np.unique(spk); idx = {k: np.where(spk == k)[0] for k in u}; r = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if y[ii].min() != y[ii].max():
            r.append(roc_auc_score(y[ii], s[ii]))
    return np.percentile(r, [2.5, 97.5])

print(f"\n{'model':12} {'LAV-DF test':>12} {'FakeAV B':>9} {'95% CI (by speaker)':>22}")
for mod in ("audio", "video", "both"):
    old = joblib.load(T / "models" / f"{mod}.joblib")
    xa, ya = sub(Ltr, mod); xb, yb = sub(FA, mod)
    new = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    new.fit(np.concatenate([xa, xb]), np.concatenate([ya, yb]))
    for name, m in ((f"{mod} old", old), (f"{mod} NEW", new)):
        sL, sB = clip_scores(m, Lte, mod), clip_scores(m, FB, mod)
        lo, hi = boot(sB, yB, spkB)
        print(f"{name:12} {roc_auc_score(yL, sL):12.3f} {roc_auc_score(yB, sB):9.3f}   [{lo:.3f}, {hi:.3f}]", flush=True)
    joblib.dump(new, T / "models" / f"{mod}_v2.joblib")
print("\nsaved *_v2.joblib in", T / "models")
