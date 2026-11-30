"""Joint training with per-dataset real/fake balance, plus FakeAV-only -> LAV-DF cross-dataset test."""
exec(open("scripts/train_joint.py").read().split('print("loading...")')[0])

def bal(clips, mod, n):
    x = X(clips, mod); y = np.concatenate([c["y"] for c in clips])
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    k = min(n // 2, len(i0), len(i1))
    i = np.concatenate([rng.choice(i0, k, replace=False), rng.choice(i1, k, replace=False)])
    return x[i], y[i], k

def boot(s, y, spk, n=200):
    u = np.unique(spk); idx = {k: np.where(spk == k)[0] for k in u}; r = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if y[ii].min() != y[ii].max():
            r.append(roc_auc_score(y[ii], s[ii]))
    return np.percentile(r, [2.5, 97.5])

Ltr, Lte, F = lavdf("train"), lavdf("test"), fakeav()
half = np.array([zlib.crc32(c["spk"].encode()) % 2 for c in F])
FA = [c for c, h in zip(F, half) if h == 0]; FB = [c for c, h in zip(F, half) if h == 1]
yL = np.array([c["clip"] for c in Lte]); yB = np.array([c["clip"] for c in FB]); spkB = np.array([c["spk"] for c in FB])
print(f"\n{'model':22} {'LAV-DF test':>12} {'FakeAV B':>9} {'CI (FakeAV B)':>16}")
for mod in ("video", "both", "audio"):
    old = joblib.load(T / "models" / f"{mod}.joblib")
    xa, ya, ka = bal(Ltr, mod, CAP); xb, yb, kb = bal(FA, mod, CAP)
    print(f"[{mod}] balanced windows: LAV-DF {2*ka}, FakeAV {2*kb}", flush=True)
    joint = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    joint.fit(np.concatenate([xa, xb]), np.concatenate([ya, yb]))
    only = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)); only.fit(xb, yb)
    for name, m in ((f"{mod} old (LAV-DF)", old), (f"{mod} joint balanced", joint), (f"{mod} FakeAV-only", only)):
        sL, sB = clip_scores(m, Lte, mod), clip_scores(m, FB, mod); lo, hi = boot(sB, yB, spkB)
        print(f"{name:22} {roc_auc_score(yL, sL):12.3f} {roc_auc_score(yB, sB):9.3f}   [{lo:.3f},{hi:.3f}]", flush=True)
    joblib.dump(joint, T / "models" / f"{mod}_v3.joblib")
