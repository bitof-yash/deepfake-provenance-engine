"""Calibrate the advisory rule: video clip score >= p95 of real clips, while audio is borderline."""
exec(open("scripts/train_joint.py").read().split('print("loading...")')[0])
import json
Lte, F = lavdf("test"), fakeav()
m = joblib.load(T / "models" / "video_v3.joblib")
split = lambda cl: ([c for c in cl if c["clip"] == 0], [c for c in cl if c["clip"] == 1])
(rL, fL), (rF, fF) = split(Lte), split(F)
sr = {"LAV-DF": clip_scores(m, rL, "video"), "FakeAV": clip_scores(m, rF, "video")}
sf = {"LAV-DF": clip_scores(m, fL, "video"), "FakeAV": clip_scores(m, fF, "video")}
thr = float(max(np.percentile(s, 95) for s in sr.values()))
for k in sr:
    print(f"{k}: real flagged {np.mean(sr[k] >= thr):.1%} | fake flagged {np.mean(sf[k] >= thr):.1%}  (n real {len(sr[k])}, fake {len(sf[k])})")
cfg = {"video_thr": round(thr, 3), "audio_lo": 0.20, "audio_hi": 0.349}
json.dump(cfg, open("models/advisory.json", "w")); print("saved", cfg)
