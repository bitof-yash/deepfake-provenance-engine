import pathlib
import pytest
from app import pipeline

CLIP = pathlib.Path.home() / "lavdf_big/LAV-DF/test/126558.mp4"


@pytest.mark.skipif(not CLIP.exists(), reason="sample clip not available")
def test_video_failure_does_not_break_analysis(monkeypatch):
    monkeypatch.setenv("DFPE_EMBED", "0")
    def boom(*a, **k):
        raise RuntimeError("clip failed")
    monkeypatch.setattr(pipeline.videomodel, "detect", boom)
    r = pipeline.analyze_file(str(CLIP), "x.mp4")
    assert r["video_score"] is None
    assert any("Video detector failed" in n for n in r["notes"])
