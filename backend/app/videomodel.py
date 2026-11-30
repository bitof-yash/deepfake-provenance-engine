"""Experimental video detector: CLIP ViT-B/32 face-crop embeddings (0.25 s windows) -> logistic regression.

LOW CONFIDENCE: trained on LAV-DF + half of FakeAVCeleb; ~0.69 AUC on LAV-DF, ~0.5 across datasets. Reported as a separate
`video_score`; it is NOT part of detection_score or routing. Mirrors scripts/extract_embeddings.py.
Set DFPE_VIDEO=0 to disable.
"""
import math
import os
import pathlib
import threading

import cv2
import numpy as np

from . import config

MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "models" / "video_window.joblib"
CLIP_NAME = "openai/clip-vit-base-patch32"
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_lock = threading.Lock()
_state = {}


def enabled() -> bool:
    return os.environ.get("DFPE_VIDEO", "1") != "0" and MODEL_PATH.exists()


def _load():
    with _lock:
        if "clf" not in _state:
            import joblib
            import torch
            from transformers import CLIPVisionModelWithProjection
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
            _state["torch"], _state["device"] = torch, device
            _state["clip"] = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME).to(device).eval()
            _state["clf"] = joblib.load(MODEL_PATH)
    return _state


def face_crops(path: str, centres: np.ndarray):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    want = {}
    for i, t in enumerate(centres):
        want.setdefault(min(int(t * fps), n_frames - 1), []).append(i)
    crops = np.zeros((len(centres), 224, 224, 3), dtype=np.float32)
    found, last_bbox, idx, got = 0, None, 0, set()
    while len(got) < len(want):
        if not cap.grab():
            break
        if idx in want:
            ok, frame = cap.retrieve()
            if ok:
                H, W = frame.shape[:2]
                scale = 320.0 / W
                small = cv2.cvtColor(cv2.resize(frame, (320, int(H * scale))), cv2.COLOR_BGR2GRAY)
                faces = CASCADE.detectMultiScale(small, 1.1, 5, minSize=(30, 30))
                if len(faces):
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                    last_bbox = (x / scale, y / scale, w / scale, h / scale)
                    found += 1
                if last_bbox is None:
                    x0, y0, x1, y1 = W // 4, H // 6, 3 * W // 4, 5 * H // 6
                else:
                    x, y, w, h = last_bbox
                    m = 0.2
                    x0, y0 = int(max(0, x - m * w)), int(max(0, y - m * h))
                    x1, y1 = int(min(W, x + (1 + m) * w)), int(min(H, y + (1 + m) * h))
                roi = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                roi = (roi - CLIP_MEAN) / CLIP_STD
                for i in want[idx]:
                    crops[i] = roi
                got.add(idx)
        idx += 1
    cap.release()
    return crops, found / max(1, len(want))


def detect(path: str, duration: float):
    """Return {score, face_fraction} or None if unavailable. Score = mean of top-20% smoothed windows."""
    w = config.EMBED_WINDOW_SECONDS
    duration = min(duration, config.MAX_ANALYZE_SECONDS)
    if not enabled() or duration < 1.0:
        return None
    n = max(1, int(duration // w))
    crops, face_frac = face_crops(path, (np.arange(n) + 0.5) * w)
    if face_frac == 0:
        return None
    s = _load()
    t = s["torch"].from_numpy(crops).permute(0, 3, 1, 2).to(s["device"])
    with s["torch"].no_grad():
        emb = s["clip"](pixel_values=t).image_embeds.float().cpu().numpy()
    emb = emb.astype(np.float16).astype(np.float32)
    p = s["clf"].predict_proba(emb)[:, 1]
    if len(p) >= 3:
        p = np.convolve(p, np.ones(3) / 3, mode="same")
    q = np.sort(p)[::-1]
    per = max(1, int(round(config.WINDOW_SECONDS / w)))
    per_second = [round(float(p[k * per:(k + 1) * per].max()), 3) for k in range(math.ceil(len(p) / per))]
    return {"score": float(q[: max(1, math.ceil(0.2 * len(q)))].mean()), "face_fraction": round(face_frac, 2),
            "per_second": per_second, "emb": emb}
