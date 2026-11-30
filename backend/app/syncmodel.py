"""Trained audio-visual sync model (contrastive, trained on real LAV-DF clips only).

Inputs are the same per-window embeddings used in training: wav2vec2 (768-d) and CLIP face crops (512-d),
both at 0.25 s. A window looks suspicious when its audio matches temporally shifted faces about as well as
its own face. Experimental: ~0.55 AUC on LAV-DF. Returns per-second scores in 0..1, or None if unavailable.
"""
import pathlib
import threading

import numpy as np

from . import config

MODEL = pathlib.Path(__file__).resolve().parent.parent / "models" / "sync.pt"
SHIFTS = (-4, -3, -2, 2, 3, 4)
_state, _lock = {}, threading.Lock()


def _load():
    with _lock:
        if "m" not in _state:
            if not MODEL.exists():
                _state["m"] = None
            else:
                import torch
                import torch.nn as nn

                def proj(i):
                    return nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))
                ck = torch.load(MODEL, map_location="cpu")
                A, V = proj(768), proj(512)
                A.load_state_dict(ck["A"]); V.load_state_dict(ck["V"])
                _state["m"] = (torch, A.eval(), V.eval())
        return _state["m"]


def detect(wav, v):
    from . import embedmodel
    m = _load()
    if m is None or v is None or wav is None or not embedmodel.enabled():
        return None
    wav = np.asarray(wav, dtype=np.float32)[: config.MAX_ANALYZE_SECONDS * config.AUDIO_SR]
    a = embedmodel.window_embeddings(wav)
    n = min(len(a), len(v))
    if n < 8:
        return None
    torch, A, V = m
    F = torch.nn.functional
    with torch.no_grad():
        za = F.normalize(A(torch.from_numpy(np.ascontiguousarray(a[:n]))), dim=1)
        zv = F.normalize(V(torch.from_numpy(np.ascontiguousarray(v[:n], dtype=np.float32))), dim=1)
        al = (za * zv).sum(1)
        sh = torch.stack([(za * torch.roll(zv, k, 0)).sum(1) for k in SHIFTS]).mean(0)
    s = np.clip(0.5 + (sh - al).numpy(), 0.0, 1.0)      # display scaling, not a calibrated probability
    per = max(1, int(round(config.WINDOW_SECONDS / config.EMBED_WINDOW_SECONDS)))
    return [round(float(s[k * per:(k + 1) * per].max()), 3) for k in range(int(np.ceil(n / per)))]
