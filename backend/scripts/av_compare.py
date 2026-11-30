"""Audio vs video vs audio+video models (top20 rule): AUC per LAV-DF category and on FakeAVCeleb (any manipulation)."""
import json, math, pathlib, zlib
import numpy as np, joblib
from sklearn.metrics import roc_auc_score, roc_curve

H = pathlib.Path.home(); T = H / "lavdf_transfer"
M = {k: joblib.load(T / "models" / f"{k}.joblib") for k in ("audio", "video", "both")}

def top20(m, x):
    p = m.predict_proba(x)[:, 1]
    if len(p) >= 3:
        p = np.convolve(p, np.ones(3) / 3, mode="same")
    q = np.sort(p)[::-1]
    return float(q[: max(1, math.ceil(0.2 * len(q)))].mean())

def scores(a, v):
    return {"audio": top20(M["audio"], a), "video": top20(M["video"], v),
            "both": top20(M["both"], np.concatenate([a, v], axis=1))}

L = {"y": [], "cat": [], **{k: [] for k in M}}
for e in json.load(open(H / "lavdf_big" / "subset.json")):
    if e["split"] != "test":
        continue
    f = H / "lavdf_big" / "emb" / "test" / (pathlib.Path(e["file"]).stem + ".npz")
    if not f.exists():
        continue
    d = np.load(f); a, v = d["a"].astype(np.float32), d["v"].astype(np.float32)
    if len(a) != len(v):
        continue
    s = scores(a, v)
    L["y"].append(int(e["category"] != "real")); L["cat"].append(e["category"])
    for k in M: L[k].append(s[k])
L = {k: np.array(v) for k, v in L.items()}

F = {"y": [], "spk": [], **{k: [] for k in M}}
for r in json.load(open(T / "fakeav_manifest.json")):
    f = T / "fakeav_embeddings" / f"{r['key']}.npz"
    if not f.exists():
        continue
    with np.load(f) as d:
        a, v, has = np.asarray(d["a"], np.float32), np.asarray(d["v"], np.float32), bool(np.asarray(d["has_audio"]).item())
    if not has or a.ndim != 2 or len(a) == 0 or len(a) != len(v):
        continue
    t = r["type"].lower().replace("_", "-").replace(" ", "")
    s = scores(a, v)
    F["y"].append(int("fakevideo" in t or "fakeaudio" in t)); F["spk"].append(r["file"].split("/")[-2])
    for k in M: F[k].append(s[k])
F = {k: np.array(v) for k, v in F.items()}
half = np.array([zlib.crc32(x.encode()) % 2 for x in F["spk"]]); A, B = half == 0, half == 1

print(f"LAV-DF test {len(L['y'])} clips | FakeAV {len(F['y'])} clips\n")
print(f"{'model':6} {'LAV all':>8} {'fake_audio':>11} {'fake_video':>11} {'fake_av':>8} {'FakeAV any':>11}")
for k in M:
    row = []
    for c in (None, "fake_audio", "fake_video", "fake_av"):
        m = (L["cat"] != "real") if c is None else (L["cat"] == c)
        m = m | (L["cat"] == "real")
        row.append(roc_auc_score(L["y"][m], L[k][m]))
    print(f"{k:6} {row[0]:8.3f} {row[1]:11.3f} {row[2]:11.3f} {row[3]:8.3f} {roc_auc_score(F['y'], F[k]):11.3f}")

print("\nthreshold at ~5% real flagged on FakeAV half A -> real/fake flagged on FakeAV B | LAV-DF")
rate = lambda s, y, t: f"{np.mean(s[y==0]>=t):5.1%} / {np.mean(s[y==1]>=t):5.1%}"
for k in M:
    fpr, _, thr = roc_curve(F["y"][A], F[k][A])
    t = thr[np.searchsorted(fpr, 0.05, side="right") - 1]
    print(f"{k:6} thr {t:.3f} | {rate(F[k][B], F['y'][B], t)} | {rate(L[k], L['y'], t)}")
