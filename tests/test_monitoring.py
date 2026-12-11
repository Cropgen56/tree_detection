"""Unit and API tests for multi-sensor field monitoring (Planetary Computer, CHIRPS, Open-Meteo)."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.config import Settings
from app.main import create_app
from app.monitoring.alerts import evaluate_plot_alerts
from app.monitoring.climate import fetch_rainfall_with_fallback
from app.monitoring.optical import compute_landsat_from_arrays, compute_s2_indices_from_arrays
from app.monitoring.radar import compute_s1_metrics_from_arrays


SAMPLE_PLOT = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"plot_name": "Orchard 1"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [77.5900, 12.9700],
                        [77.5910, 12.9700],
                        [77.5910, 12.9710],
                        [77.5900, 12.9710],
                        [77.5900, 12.9700],
                    ]
                ],
            },
        }
    ],
}

SAMPLE_TREES = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"poly_id": 0, "score": 0.91},
            "geometry": {"type": "Point", "coordinates": [77.5905, 12.9705]},
        }
    ],
}


def test_optical_and_radar_index_math():
    plot_mask = np.ones((8, 8), dtype=bool)
    tree_mask = np.zeros((8, 8), dtype=bool)
    tree_mask[3:5, 3:5] = True

    # BOA offset +1000: B04=1500 (->0.05), B05=2000 (->0.10), B08=5000 (->0.40), B11=3000 (->0.20)
    scl = np.full((8, 8), 4, dtype=np.float32)
    scl[0, :2] = 9  # cloud pixels excluded
    arrays_s2 = {
        "B04": np.full((8, 8), 1500.0, dtype=np.float32),
        "B05": np.full((8, 8), 2000.0, dtype=np.float32),
        "B08": np.full((8, 8), 5000.0, dtype=np.float32),
        "B11": np.full((8, 8), 3000.0, dtype=np.float32),
        "SCL": scl,
    }
    s2 = compute_s2_indices_from_arrays(arrays_s2, plot_mask, tree_mask=tree_mask, has_boa_offset=True)
    assert s2 is not None
    assert pytest.approx(s2["ndvi"], abs=1e-3) == (0.40 - 0.05) / (0.40 + 0.05)
    assert pytest.approx(s2["ndre"], abs=1e-3) == (0.40 - 0.10) / (0.40 + 0.10)
    assert pytest.approx(s2["ndmi"], abs=1e-3) == (0.40 - 0.20) / (0.40 + 0.20)
    assert pytest.approx(s2["tree_ndvi"], abs=1e-3) == s2["ndvi"]

    # Landsat C2 L2 thermal: dn=45300 -> 45300*0.00341802 + 149 - 273.15 ~= 30.69 C
    arrays_ls = {
        "red": np.full((8, 8), 10000.0, dtype=np.float32),
        "nir08": np.full((8, 8), 22000.0, dtype=np.float32),
        "lwir11": np.full((8, 8), 45300.0, dtype=np.float32),
        "qa_pixel": np.zeros((8, 8), dtype=np.float32),
    }
    ls = compute_landsat_from_arrays(arrays_ls, plot_mask)
    assert ls is not None
    assert 30.0 < ls["lst_c"] < 31.5
    assert ls["landsat_ndvi"] > 0.3

    # Sentinel-1 RTC linear backscatter
    arrays_s1 = {
        "vv": np.full((8, 8), 0.10, dtype=np.float32),
        "vh": np.full((8, 8), 0.025, dtype=np.float32),
    }
    s1 = compute_s1_metrics_from_arrays(arrays_s1, plot_mask, tree_mask=tree_mask)
    assert s1 is not None
    assert pytest.approx(s1["rvi"], abs=1e-3) == 4.0 * 0.025 / 0.125
    assert pytest.approx(s1["vh_db"], abs=0.1) == -16.0


def test_rainfall_chirps_and_open_meteo_fallback():
    session = MagicMock()
    geom = SAMPLE_PLOT["features"][0]["geometry"]

    # Case 1: CHIRPS succeeds
    def fake_chirps_get(url, params=None, timeout=10):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if "submitDataRequest" in url:
            resp.json.return_value = ["job-123"]
        elif "getDataRequestProgress" in url:
            resp.json.return_value = [100.0]
        else:
            resp.json.return_value = {
                "data": [
                    {"isodate": "01/01/2026", "value": {"avg": 12.5}},
                    {"isodate": "01/02/2026", "value": {"avg": 0.0}},
                ]
            }
        return resp

    session.get.side_effect = fake_chirps_get
    r1 = fetch_rainfall_with_fallback(
        session,
        "https://climateserv.example/api",
        "https://openmeteo.example/v1/archive",
        geom,
        12.97,
        77.59,
        datetime(2026, 1, 1).date(),
        datetime(2026, 1, 2).date(),
    )
    assert r1["source"] == "chirps"
    assert r1["total_rainfall_mm"] == 12.5
    assert r1["dry_days_streak"] == 1

    # Case 2: CHIRPS fails -> falls back to Open-Meteo
    def fake_fallback_get(url, params=None, timeout=10):
        if "climateserv" in url:
            raise RuntimeError("ClimateSERV down")
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "daily": {"time": ["2026-01-01", "2026-01-02"], "precipitation_sum": [3.0, 4.5]}
        }
        return resp

    session.get.side_effect = fake_fallback_get
    r2 = fetch_rainfall_with_fallback(
        session,
        "https://climateserv.example/api",
        "https://openmeteo.example/v1/archive",
        geom,
        12.97,
        77.59,
        datetime(2026, 1, 1).date(),
        datetime(2026, 1, 2).date(),
    )
    assert r2["source"] == "open-meteo-fallback"
    assert r2["total_rainfall_mm"] == 7.5


def test_alert_rules():
    s2 = [
        {"date": "2026-01-01", "ndvi": 0.65, "ndre": 0.40, "ndmi": 0.20},
        {"date": "2026-02-01", "ndvi": 0.66, "ndre": 0.41, "ndmi": 0.21},
        {"date": "2026-03-01", "ndvi": 0.45, "ndre": 0.30, "ndmi": 0.01},
    ]
    s1 = [
        {"date": "2026-01-05", "rvi": 0.65, "vh_db": -12.0},
        {"date": "2026-03-05", "rvi": 0.50, "vh_db": -14.0},
    ]
    ls = [{"date": "2026-03-02", "lst_c": 37.5}]
    rain = {"last_30d_rainfall_mm": 4.0, "dry_days_streak": 25}

    status, alerts = evaluate_plot_alerts(s2, s1, ls, rain)
    assert status == "stress"
    codes = {a["code"] for a in alerts}
    assert "canopy_loss" in codes
    assert "water_heat_stress" in codes


def test_monitor_endpoints_and_stream(tmp_path: Path, monkeypatch):
    app = create_app(Settings(ckpt_path=str(tmp_path / "missing.pt"), device="cpu"))

    def _fake_item(dt_str: str, item_id: str, extra_props=None):
        return SimpleNamespace(
            id=item_id,
            datetime=datetime.fromisoformat(dt_str).replace(tzinfo=timezone.utc),
            properties=extra_props or {},
            assets={},
        )

    monkeypatch.setattr("app.monitoring.service.open_stac_catalog", lambda url: object())
    monkeypatch.setattr(
        "app.monitoring.service.search_stac_items",
        lambda catalog, col, bbox, s, e, max_items, query=None: (
            [_fake_item("2026-01-10", "s2_1", {"s2:processing_baseline": "05.00"}),
             _fake_item("2026-02-10", "s2_2", {"s2:processing_baseline": "05.00"})]
            if col == "sentinel-2-l2a"
            else [_fake_item("2026-01-15", "s1_1"), _fake_item("2026-02-15", "s1_2")]
            if col == "sentinel-1-rtc"
            else [_fake_item("2026-02-12", "ls_1")]
        ),
    )

    def fake_read_assets(item, asset_resamplings, target_tf, width, height):
        shape = (height, width)
        if item.id.startswith("s2"):
            b08 = 4500.0 if item.id == "s2_1" else 4800.0
            return {
                "B04": np.full(shape, 1600.0, dtype=np.float32),
                "B05": np.full(shape, 2100.0, dtype=np.float32),
                "B08": np.full(shape, b08, dtype=np.float32),
                "B11": np.full(shape, 2600.0, dtype=np.float32),
                "SCL": np.full(shape, 4.0, dtype=np.float32),
            }
        if item.id.startswith("s1"):
            return {
                "vv": np.full(shape, 0.10, dtype=np.float32),
                "vh": np.full(shape, 0.025, dtype=np.float32),
            }
        return {
            "red": np.full(shape, 10000.0, dtype=np.float32),
            "nir08": np.full(shape, 22000.0, dtype=np.float32),
            "lwir11": np.full(shape, 45000.0, dtype=np.float32),
            "qa_pixel": np.zeros(shape, dtype=np.float32),
        }

    monkeypatch.setattr("app.monitoring.optical.read_stac_assets", fake_read_assets)
    monkeypatch.setattr("app.monitoring.radar.read_stac_assets", fake_read_assets)
    monkeypatch.setattr(
        "app.monitoring.service.fetch_rainfall_with_fallback",
        lambda **kwargs: {
            "source": "chirps",
            "fallback_reason": None,
            "series": [{"date": "2026-02-10", "rainfall_mm": 18.0}],
            "total_rainfall_mm": 18.0,
            "last_30d_rainfall_mm": 18.0,
            "dry_days_streak": 0,
        },
    )

    with TestClient(app) as client:
        # 1. Sync POST /monitor with tree points (no checkpoint needed)
        r = client.post(
            "/monitor",
            json={
                "geojson": SAMPLE_PLOT,
                "trees": SAMPLE_TREES,
                "start_date": "2026-01-01",
                "end_date": "2026-02-28",
            },
        )
        assert r.status_code == 200
        body = r.json()
        plot = body["plots"][0]
        assert plot["status"] == "healthy"
        assert plot["summary"]["tree_count"] == 1
        assert plot["summary"]["tree_masked"] is True
        assert plot["summary"]["s2_scenes"] == 2
        assert plot["summary"]["s1_scenes"] == 2
        assert plot["summary"]["landsat_scenes"] == 1
        assert plot["summary"]["rainfall_source"] == "chirps"

        # Verify NDVI PNG overlay decodes cleanly
        ndvi_ov = plot["overlays"]["ndvi"]
        img = Image.open(io.BytesIO(base64.b64decode(ndvi_ov["image_base64"])))
        assert img.mode == "RGBA"

        # 2. SSE POST /monitor/stream
        with client.stream(
            "POST",
            "/monitor/stream",
            json={"geojson": SAMPLE_PLOT, "start_date": "2026-01-01", "end_date": "2026-02-28"},
        ) as sresp:
            assert sresp.status_code == 200
            raw = sresp.read().decode("utf-8")
        assert "event: progress" in raw
        assert "event: result" in raw
        assert "searching_stac" in raw
        assert "sentinel2" in raw
        assert "sentinel1" in raw
        assert "landsat" in raw
        assert "rainfall" in raw

        # 3. Multipart /monitor/upload/stream
        with client.stream(
            "POST",
            "/monitor/upload/stream?start_date=2026-01-01&end_date=2026-02-28",
            files={"file": ("plot.geojson", json.dumps(SAMPLE_PLOT).encode("utf-8"), "application/geo+json")},
        ) as uresp:
            assert uresp.status_code == 200
            uraw = uresp.read().decode("utf-8")
        assert "event: result" in uraw


def test_cloudy_early_skip_and_flaky_scene_resilience(monkeypatch):
    from rasterio.transform import from_origin
    from app.monitoring.optical import fetch_landsat_series, fetch_sentinel2_series

    tf = from_origin(0, 100, 10, 10)
    mask = np.ones((8, 8), dtype=bool)
    items = [
        SimpleNamespace(id="cloudy", datetime=datetime(2026, 1, 1, tzinfo=timezone.utc), properties={}, assets={}),
        SimpleNamespace(id="flaky", datetime=datetime(2026, 1, 5, tzinfo=timezone.utc), properties={}, assets={}),
        SimpleNamespace(id="clear", datetime=datetime(2026, 1, 10, tzinfo=timezone.utc), properties={}, assets={}),
    ]
    requested_keys = []

    def fake_read(item, asset_resamplings, target_tf, width, height):
        requested_keys.append((item.id, sorted(asset_resamplings.keys())))
        if item.id == "flaky":
            raise OSError("transient network timeout")
        if item.id == "cloudy":
            return {"SCL": np.full((8, 8), 9.0, dtype=np.float32), "qa_pixel": np.full((8, 8), 8.0, dtype=np.float32)}
        return {
            "SCL": np.full((8, 8), 4.0, dtype=np.float32),
            "B04": np.full((8, 8), 1500.0, dtype=np.float32),
            "B05": np.full((8, 8), 2000.0, dtype=np.float32),
            "B08": np.full((8, 8), 5000.0, dtype=np.float32),
            "B11": np.full((8, 8), 3000.0, dtype=np.float32),
            "qa_pixel": np.zeros((8, 8), dtype=np.float32),
            "red": np.full((8, 8), 10000.0, dtype=np.float32),
            "nir08": np.full((8, 8), 22000.0, dtype=np.float32),
            "lwir11": np.full((8, 8), 45000.0, dtype=np.float32),
        }

    monkeypatch.setattr("app.monitoring.optical.read_stac_assets", fake_read)

    s2_res, _ = fetch_sentinel2_series(items, tf, 8, 8, mask)
    assert len(s2_res) == 1
    assert s2_res[0]["date"] == "2026-01-10"
    # Cloudy S2 item should only have requested SCL, never B04/B05/B08/B11
    assert [keys for iid, keys in requested_keys if iid == "cloudy"] == [["SCL"]]

    ls_res = fetch_landsat_series(items, tf, 8, 8, mask)
    assert len(ls_res) == 1
    assert ls_res[0]["date"] == "2026-01-10"
    assert [keys for iid, keys in requested_keys if iid == "cloudy"] == [["SCL"], ["qa_pixel"]]


def test_sse_keepalive_heartbeat():
    import asyncio, time
    from app.sse import stream_worker_response

    async def run_test():
        def slow_worker(emit):
            time.sleep(0.08)
            return {"ok": True}

        resp = stream_worker_response(slow_worker, heartbeat_s=0.02)
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
        joined = "".join(chunks)
        assert ": keepalive" in joined
        assert "event: result" in joined

    asyncio.run(run_test())
