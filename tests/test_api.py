"""Tests for the tree detection FastAPI backend."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import segmentation_models_pytorch as smp
from shapely.geometry import Point, shape
import torch

from app.config import Settings
from app.main import create_app


SAMPLE_FEATURE_COLLECTION = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"plot_name": "Plot A", "crop": "mango"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [77.5900, 12.9700],
                        [77.5908, 12.9700],
                        [77.5908, 12.9708],
                        [77.5900, 12.9708],
                        [77.5900, 12.9700],
                    ]
                ],
            },
        }
    ],
}


def _make_png_bytes(color: tuple[int, int, int] = (40, 110, 50)) -> bytes:
    arr = np.full((256, 256, 3), color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _save_test_checkpoint(path: Path, head_bias: float = 0.0) -> None:
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    torch.nn.init.zeros_(model.segmentation_head[0].weight)
    torch.nn.init.constant_(model.segmentation_head[0].bias, head_bias)
    torch.save(
        {
            "model": model.state_dict(),
            "thr": 0.35,
            "min_dist": 6,
            "zoom": 18,
            "crop": 256,
            "metrics": {"precision": 0.9, "recall": 0.9, "f1": 0.9},
        },
        path,
    )


def _mock_tile_session(service, color: tuple[int, int, int] = (40, 110, 50)):
    png_bytes = _make_png_bytes(color=color)
    mock_get = MagicMock()

    def fake_get(url, timeout=30.0, **kwargs):
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        resp.content = png_bytes
        return resp

    mock_get.side_effect = fake_get
    service.session.get = mock_get
    return mock_get


def test_health_before_and_after_checkpoint_reload(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    with TestClient(app) as client:
        r1 = client.get("/health")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["status"] == "waiting_for_checkpoint"
        assert d1["model_loaded"] is False

        r_pred = client.post("/predict", json={"geojson": SAMPLE_FEATURE_COLLECTION})
        assert r_pred.status_code == 503

        _save_test_checkpoint(ckpt)
        r_rel = client.post("/reload")
        assert r_rel.status_code == 200
        d2 = r_rel.json()
        assert d2["status"] == "ok"
        assert d2["model_loaded"] is True
        assert d2["model_meta"]["zoom"] == 18
        assert pytest.approx(d2["model_meta"]["thr"], rel=1e-5) == 0.35


def test_predict_real_unet_and_heatmap_output(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt, head_bias=2.5)  # sigmoid(2.5) ~= 0.924 across interior
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    with TestClient(app) as client:
        service = client.app.state.service
        mock_get = _mock_tile_session(service)

        resp = client.post("/predict", json={"geojson": SAMPLE_FEATURE_COLLECTION})
        assert resp.status_code == 200
        data = resp.json()

        assert data["total_tree_count"] == data["plots"][0]["tree_count"]
        assert data["total_tree_count"] > 0
        assert data["params_used"]["zoom"] == 18
        assert pytest.approx(data["params_used"]["threshold"], rel=1e-5) == 0.35
        assert data["params_used"]["min_dist_px"] == 6
        assert data["params_used"]["buffer_m"] == 25.0
        assert data["params_used"]["include_heatmap"] is True
        assert data["params_used"]["heatmap_max_dim"] == 1024
        assert len(data["trees"]["features"]) == data["total_tree_count"]
        assert len(data["polygons"]["features"]) == 1
        assert data["polygons"]["features"][0]["properties"]["tree_count"] == data["total_tree_count"]
        assert data["polygons"]["features"][0]["properties"]["plot_name"] == "Plot A"

        # Verify all returned points actually fall inside or on the boundary of the polygon
        poly = shape(SAMPLE_FEATURE_COLLECTION["features"][0]["geometry"])
        for feat in data["trees"]["features"]:
            pt = Point(*feat["geometry"]["coordinates"])
            assert poly.buffer(1e-7).covers(pt)
            assert 0.35 <= feat["properties"]["score"] <= 1.0

        # Verify heatmap PNG decodes cleanly and bounds match polygon bbox closely
        hm = data["plots"][0]["heatmap"]
        assert hm is not None
        assert hm["content_type"] == "image/png"
        raw_png = base64.b64decode(hm["image_base64"])
        img = Image.open(io.BytesIO(raw_png))
        assert img.mode == "RGBA"
        assert img.size == (hm["width"], hm["height"])
        west, south, east, north = hm["bounds_4326"]
        assert west < east and south < north
        assert west <= 77.5900 + 1e-4 and east >= 77.5908 - 1e-4

        # Second call on the same polygon should hit the tile cache with zero new tile HTTP requests
        tile_calls = lambda: sum(1 for c in mock_get.call_args_list if "identify" not in str(c.args[0]))
        calls_after_first = tile_calls()
        assert calls_after_first > 0
        resp2 = client.post(
            "/predict?include_heatmap=false&threshold=0.5&buffer_m=10",
            json=SAMPLE_FEATURE_COLLECTION,
        )
        assert resp2.status_code == 200
        d2 = resp2.json()
        assert d2["plots"][0]["heatmap"] is None
        assert d2["params_used"]["include_heatmap"] is False
        assert pytest.approx(d2["params_used"]["threshold"], rel=1e-5) == 0.5
        assert d2["params_used"]["buffer_m"] == 10.0
        assert tile_calls() == calls_after_first


def test_predict_deterministic_peak_counting_and_nodata_filter(tmp_path: Path, monkeypatch):
    from rasterio.transform import rowcol
    from shapely.ops import transform as shapely_transform
    from app.inference import _TO_3857, fetch_esri_bounds

    ckpt = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt)
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    poly_4326 = shape(SAMPLE_FEATURE_COLLECTION["features"][0]["geometry"])
    poly_3857 = shapely_transform(_TO_3857.transform, poly_4326)
    cx_3857, cy_3857 = poly_3857.centroid.x, poly_3857.centroid.y

    # Discover the exact pixel coordinate of the polygon centroid inside the fetched tile mosaic
    orig_fetch = fetch_esri_bounds
    captured_tf = {}

    def spy_fetch(*args, **kwargs):
        img, tf, res = orig_fetch(*args, **kwargs)
        captured_tf["tf"] = tf
        return img, tf, res

    def fake_predict_heatmap(img, model, device, **kwargs):
        h, w, _ = img.shape
        hm = np.zeros((h, w), dtype=np.float32)
        cy, cx = rowcol(captured_tf["tf"], cx_3857, cy_3857)
        hm[cy, cx] = 0.95
        hm[cy + 10, cx + 10] = 0.88
        # Put a peak near the outer buffer corner (outside the polygon)
        hm[1, 1] = 0.99
        return hm

    monkeypatch.setattr("app.inference.fetch_esri_bounds", spy_fetch)
    monkeypatch.setattr("app.inference.predict_heatmap", fake_predict_heatmap)

    with TestClient(app) as client:
        service = client.app.state.service
        _mock_tile_session(service, color=(50, 120, 50))
        r1 = client.post("/predict", json={"geojson": SAMPLE_FEATURE_COLLECTION})
        assert r1.status_code == 200
        assert r1.json()["total_tree_count"] == 2

        # All-black nodata tiles should suppress detections completely
        service.tile_cache._data.clear()
        _mock_tile_session(service, color=(0, 0, 0))
        r2 = client.post("/predict", json={"geojson": SAMPLE_FEATURE_COLLECTION})
        assert r2.status_code == 200
        assert r2.json()["total_tree_count"] == 0


def test_predict_upload_and_validation_errors(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt, head_bias=-4.6)
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu", max_tiles=2))

    with TestClient(app) as client:
        _mock_tile_session(client.app.state.service)

        # Upload a GeoJSON file with numeric property types
        payload = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"field_id": 101, "area_ha": 0.8},
                    "geometry": SAMPLE_FEATURE_COLLECTION["features"][0]["geometry"],
                }
            ],
        }
        r_up = client.post(
            "/predict/upload",
            files={"file": ("plots.geojson", json.dumps(payload).encode("utf-8"), "application/geo+json")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["plots"][0]["properties"]["field_id"] == 101

        # Invalid GeoJSON type -> 422
        r_bad = client.post("/predict", json={"type": "Point", "coordinates": [77.59, 12.97]})
        assert r_bad.status_code == 422

        # Huge polygon exceeding max_tiles=2 -> 400
        huge_poly = {
            "type": "Polygon",
            "coordinates": [[[77.0, 12.0], [77.5, 12.0], [77.5, 12.5], [77.0, 12.5], [77.0, 12.0]]],
        }
        r_huge = client.post("/predict", json=huge_poly)
        assert r_huge.status_code == 400


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_predict_mps_auto_device(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt, head_bias=-1.0)
    app = create_app(Settings(ckpt_path=str(ckpt), device=""))

    with TestClient(app) as client:
        service = client.app.state.service
        assert service.device == "mps"
        _mock_tile_session(service)
        resp = client.post("/predict", json={"geojson": SAMPLE_FEATURE_COLLECTION})
        assert resp.status_code == 200
        assert resp.json()["plots"][0]["heatmap"] is not None


def test_ui_static_routes_and_docs(tmp_path: Path):
    ckpt = tmp_path / "missing.pt"
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "Tree Detection" in r_ui.text

        r_css = client.get("/styles.css")
        assert r_css.status_code == 200

        for js_path in ("/js/sse.js", "/js/map.js", "/js/counter.js", "/js/monitor.js", "/js/main.js"):
            r_js = client.get(js_path)
            assert r_js.status_code == 200

        r_docs = client.get("/docs")
        assert r_docs.status_code == 200

        r_health = client.get("/health")
        assert r_health.status_code == 200


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_predict_stream_and_upload_stream_events(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt, head_bias=2.5)
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    with TestClient(app) as client:
        _mock_tile_session(client.app.state.service)

        with client.stream("POST", "/predict/stream", json=SAMPLE_FEATURE_COLLECTION) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            raw = resp.read().decode("utf-8")

        events = _parse_sse_events(raw)
        stages = [data["stage"] for name, data in events if name == "progress"]
        for expected in ("starting", "fetching_imagery", "running_inference", "detecting_trees", "rendering_heatmap", "plot_done"):
            assert expected in stages

        results = [data for name, data in events if name == "result"]
        assert len(results) == 1
        assert results[0]["total_tree_count"] > 0
        assert results[0]["plots"][0]["heatmap"] is not None

        # Also test /predict/upload/stream
        raw_geo = json.dumps(SAMPLE_FEATURE_COLLECTION).encode("utf-8")
        with client.stream(
            "POST",
            "/predict/upload/stream",
            files={"file": ("plots.geojson", raw_geo, "application/geo+json")},
        ) as resp_up:
            assert resp_up.status_code == 200
            up_events = _parse_sse_events(resp_up.read().decode("utf-8"))
        assert any(name == "result" for name, _ in up_events)


def test_predict_stream_errors(tmp_path: Path):
    ckpt = tmp_path / "missing.pt"
    app_missing = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))
    with TestClient(app_missing) as client:
        r_503 = client.post("/predict/stream", json=SAMPLE_FEATURE_COLLECTION)
        assert r_503.status_code == 503

    ckpt_ok = tmp_path / "best.pt"
    _save_test_checkpoint(ckpt_ok)
    app_small_cap = create_app(Settings(ckpt_path=str(ckpt_ok), device="cpu", max_tiles=2))
    with TestClient(app_small_cap) as client:
        huge_poly = {
            "type": "Polygon",
            "coordinates": [[[77.0, 12.0], [77.5, 12.0], [77.5, 12.5], [77.0, 12.5], [77.0, 12.0]]],
        }
        with client.stream("POST", "/predict/stream", json=huge_poly) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events(resp.read().decode("utf-8"))
        err_events = [data for name, data in events if name == "error"]
        assert len(err_events) == 1
        assert err_events[0]["status_code"] == 400


def test_esri_tile_retries_on_remote_disconnected(tmp_path: Path):
    import requests
    from app.inference import TileCache, fetch_esri_bounds

    png_bytes = _make_png_bytes()
    calls = {"n": 0}
    session = MagicMock()

    def flaky_get(url, timeout=30.0, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.ConnectionError("Remote end closed connection without response")
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        resp.content = png_bytes
        return resp

    session.get.side_effect = flaky_get
    img, _, _ = fetch_esri_bounds(
        bounds_3857=(8637200.0, 1456300.0, 8637250.0, 1456350.0),
        zoom=18,
        tile_url="https://example.test/{z}/{y}/{x}",
        session=session,
        tile_cache=TileCache(max_entries=32),
    )
    assert img.shape[2] == 3
    assert calls["n"] >= 2
