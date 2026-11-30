"""Train an audio-visual sync model (contrastive, real clips only) on cached per-window embeddings."""
import json, math, pathlib, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

H = pathlib.Path.home(); E = H / "lavdf_big" / "emb"; OUT = H / "lavdf_transfer" / "models" / "sync.pt"
random.seed(0); torch.manual_seed(0)
sub = json.load(open(H / "lavdf_big" / "subset.json"))

def load(split, only_real=False):
    out = []
    for e in sub:
        if e["split"] != split or (only_real and e["category"] != "real"):
            continue
        f = E / split / (pathlib.Path(e["file"]).stem + ".npz")
        if not f.exists():
            continue
        d = np.load(f); a, v = d["a"].astype(np.float32), d["v"].astype(np.float32)
        if len(a) != len(v) or len(a) < 8:
            continue
        out.append((e["category"], a, v))
    return out

train, test = load("train", True), load("test")
print(f"train real clips {len(train)} | test clips {len(test)}")

def proj(i):
    return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))
A, V = proj(768), proj(512)
opt = torch.optim.AdamW(list(A.parameters()) + list(V.parameters()), lr=1e-3, weight_decay=1e-2)

for ep in range(30):
    random.shuffle(train); A.train(); V.train(); tot = 0
    for i in range(0, len(train), 32):
        b = train[i:i + 32]
        a = torch.from_numpy(np.concatenate([x[1] for x in b])); v = torch.from_numpy(np.concatenate([x[2] for x in b]))
        za, zv = F.normalize(A(a), dim=1), F.normalize(V(v), dim=1)
        lg = za @ zv.T / 0.07; y = torch.arange(len(a))
        loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    if ep % 5 == 4:
        print(f"epoch {ep+1} loss {tot / math.ceil(len(train) / 32):.3f}", flush=True)

A.eval(); V.eval()
torch.save({"A": A.state_dict(), "V": V.state_dict()}, OUT)

@torch.no_grad()
def clip_score(a, v):
    za = F.normalize(A(torch.from_numpy(a)), dim=1); zv = F.normalize(V(torch.from_numpy(v)), dim=1)
    al = (za * zv).sum(1)
    sh = torch.stack([(za * torch.roll(zv, k, 0)).sum(1) for k in (-4, -3, -2, 2, 3, 4)]).mean(0)
    s = (sh - al).numpy()                      # high = aligned pair looks no better than a shifted one
    q = np.sort(s)[::-1]
    return float(q[:max(1, math.ceil(0.2 * len(q)))].mean())

cats = np.array([c for c, _, _ in test]); sc = np.array([clip_score(a, v) for _, a, v in test])
print("\nTrained sync model, LAV-DF test AUC (real vs ...)")
for c in ("fake_audio", "fake_video", "fake_av", "ALL"):
    m = (cats != "real") | (cats == "real") if c == "ALL" else ((cats == c) | (cats == "real"))
    y = (cats[m] != "real").astype(int)
    print(f"{c:11} {roc_auc_score(y, sc[m]):.3f}")
