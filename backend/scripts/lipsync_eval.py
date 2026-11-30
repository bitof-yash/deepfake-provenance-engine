"""Lip-sync heuristic eval on LAV-DF test: clip score = mean of per-window lipsync scores."""
import json, pathlib, random, sys, os
os.environ["DFPE_EMBED"] = "0"; os.environ["DFPE_VIDEO"] = "0"
import numpy as np
from sklearn.metrics import roc_auc_score
from app import pipeline

H = pathlib.Path.home(); N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
subset = [e for e in json.load(open(H / "lavdf_big" / "subset.json")) if e["split"] == "test"]
random.seed(0)
rows = []
for cat in ("real", "fake_audio", "fake_video", "fake_av"):
    pool = [e for e in subset if e["category"] == cat]
    random.shuffle(pool)
    for e in pool[:N]:
        p = H / "lavdf_big" / "LAV-DF" / "test" / (pathlib.Path(e["file"]).stem + ".mp4")
        if not p.exists():
            continue
        try:
            r = pipeline.analyze_file(str(p), p.name)
        except Exception as ex:
            print("skip", p.name, ex); continue
        ls = [w.get("lipsync") for w in r["windows"]]
        ok = [x for x in ls if x is not None]
        rows.append((cat, float(np.mean(ok)) if ok else None, len(ok) / max(1, len(ls))))
    print(cat, "done", flush=True)

cats = np.array([r[0] for r in rows]); sc = np.array([np.nan if r[1] is None else r[1] for r in rows])
cov = np.array([r[2] for r in rows]); has = ~np.isnan(sc)
print(f"\nclips {len(rows)} | with lipsync score {has.sum()} | mean window coverage {cov.mean():.2f}")
for c in ("real", "fake_audio", "fake_video", "fake_av"):
    m = cats == c
    print(f"{c:11} n={m.sum():3} scored={int((m & has).sum()):3} mean={np.nanmean(sc[m]) if (m & has).any() else float('nan'):.3f}")
for c in ("fake_audio", "fake_video", "fake_av", "ALL"):
    m = has & ((cats != "real") if c == "ALL" else ((cats == c) | (cats == "real")))
    y = (cats[m] != "real").astype(int)
    if y.min() != y.max():
        print(f"AUC real vs {c:10}: {roc_auc_score(y, sc[m]):.3f}")
