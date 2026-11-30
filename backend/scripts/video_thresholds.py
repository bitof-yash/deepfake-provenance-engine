"""Video model, top20 rule: AUC + thresholds picked on FakeAV speaker-half A, reported on half B and LAV-DF test."""
import json, math, pathlib, zlib
import numpy as np, joblib
from sklearn.metrics import roc_auc_score, roc_curve

H = pathlib.Path.home(); T = H / "lavdf_transfer"
model = joblib.load(T / "models" / "video.joblib")

def top20(v):
    p = model.predict_proba(v)[:, 1]
    if len(p) >= 3:
        p = np.convolve(p, np.ones(3) / 3, mode="same")
    q = np.sort(p)[::-1]
    return float(q[: max(1, math.ceil(0.2 * len(q)))].mean())

ly, ls = [], []
for e in json.load(open(H / "lavdf_big" / "subset.json")):
    if e["split"] != "test" or e["category"] not in ("real", "fake_video", "fake_av"):
        continue
    f = H / "lavdf_big" / "emb" / "test" / (pathlib.Path(e["file"]).stem + ".npz")
    if f.exists():
        ly.append(int(e["category"] != "real")); ls.append(top20(np.load(f)["v"].astype(np.float32)))
ly, ls = np.array(ly), np.array(ls)

fy, fs, spk = [], [], []
for r in json.load(open(T / "fakeav_manifest.json")):
    f = T / "fakeav_embeddings" / f"{r['key']}.npz"
    if not f.exists():
        continue
    with np.load(f) as d:
        v = np.asarray(d["v"], np.float32)
    if v.ndim != 2 or len(v) == 0:
        continue
    fy.append(int("fakevideo" in r["type"].lower().replace("_", "-").replace(" ", "")))
    fs.append(top20(v)); spk.append(r["file"].split("/")[-2])
fy, fs = np.array(fy), np.array(fs)
half = np.array([zlib.crc32(x.encode()) % 2 for x in spk]); A, B = half == 0, half == 1

print(f"AUC  LAV-DF {roc_auc_score(ly, ls):.3f} | FakeAV {roc_auc_score(fy, fs):.3f}  (FakeAV real clips: {int((fy==0).sum())})")
rate = lambda s, y, t: f"{np.mean(s[y==0]>=t):5.1%} / {np.mean(s[y==1]>=t):5.1%}"
fpr, _, thr = roc_curve(fy[A], fs[A])
print("target FPR on A | thr | FakeAV B real/fake flagged | LAV-DF real/fake flagged")
for tgt in (0.05, 0.10, 0.20):
    t = thr[np.searchsorted(fpr, tgt, side="right") - 1]
    print(f"{tgt:>5.0%} | {t:.3f} | {rate(fs[B], fy[B], t)} | {rate(ls, ly, t)}")
