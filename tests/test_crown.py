"""Unit and integration tests for the dual-head tree crown detection pipeline."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import geopandas as gpd
import numpy as np
from PIL import Image
from pyproj import Transformer
import pytest
from rasterio.transform import from_origin
import segmentation_models_pytorch as smp
from shapely.geometry import Point, shape
from shapely.ops import transform as shapely_transform
import torch

from app.config import Settings
from app.crown import detect_crowns, predict_crown_maps, vectorize_crowns_to_wgs84
from app.inference import load_tree_model
from app.main import create_app


SAMPLE_PLOT = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"plot_name": "Crown Plot 1"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [77.5900, 12.9700],
                        [77.5906, 12.9700],
                        [77.5906, 12.9706],
                        [77.5900, 12.9706],
                        [77.5900, 12.9700],
                    ]
                ],
            },
        }
    ],
}


def _make_png_bytes(color: tuple[int, int, int] = (45, 115, 55)) -> bytes:
    arr = np.full((256, 256, 3), color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _save_crown_checkpoint(
    path: Path,
    centre_bias: float = -4.0,
    log_r_bias: float = 0.0,
    r0: float = 1.189,
    gsd: float = 0.30,
    crop: int = 160,
    threshold: float = 0.2,
    min_dist_m: float = 1.8,
) -> None:
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2, activation=None)
    with torch.no_grad():
        model.segmentation_head[0].weight.zero_()
        model.segmentation_head[0].bias.copy_(torch.tensor([centre_bias, log_r_bias]))
    torch.save(
        {
            "model": model.state_dict(),
            "metrics": {
                "precision": 0.87,
                "recall": 0.88,
                "f1": 0.875,
                "radius_mae_m": 0.174,
                "threshold": threshold,
            },
            "epoch": 20,
            "gsd": gsd,
            "r0": r0,
            "crop": crop,
            "zoom": 18,
            "min_dist": min_dist_m,
        },
        path,
    )


def _mock_tile_session(service):
    png_bytes = _make_png_bytes()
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


def test_predict_crown_maps_dual_head_math(tmp_path: Path):
    ckpt = tmp_path / "crown_best.pt"
    log_r = math.log(1.5 / 1.189)
    _save_crown_checkpoint(ckpt, centre_bias=1.5, log_r_bias=log_r, r0=1.189, crop=160)

    model, meta = load_tree_model(str(ckpt), device="cpu")
    assert meta["model_type"] == "crown"
    assert meta["num_classes"] == 2

    img = np.full((90, 110, 3), 80, dtype=np.uint8)
    heat, radii = predict_crown_maps(img, model, device="cpu", crop=160, r0=1.189, batch_size=4)
    assert heat.shape == (90, 110)
    assert radii.shape == (90, 110)
    expected_p = 1.0 / (1.0 + math.exp(-1.5))
    assert np.allclose(heat, expected_p, atol=1e-3)
    assert np.allclose(radii, 1.5, atol=1e-2)


def test_detect_crowns_euclidean_disk_and_plateau_collapse():
    gsd = 0.30
    heat = np.zeros((60, 60), dtype=np.float32)
    radii = np.full((60, 60), 1.4, dtype=np.float32)
    valid = np.ones((60, 60), dtype=bool)

    # Flat plateau should collapse to 1 peak
    heat[10:12, 10:12] = 0.90
    # Peak within min_dist_m (1.8 m = 6 px) should be suppressed by stronger peak
    heat[30, 30] = 0.95
    heat[30, 34] = 0.70
    # Peak 8 px away (2.4 m > 1.8 m) should be kept
    heat[30, 38] = 0.80
    # Masked-out peak should be ignored
    heat[50, 50] = 0.99
    valid[50, 50] = False

    pred = detect_crowns(heat, radii, threshold=0.2, valid=valid, gsd=gsd, min_dist_m=1.8)
    assert pred.shape == (3, 4)
    assert np.allclose(pred[:, 2], 1.4)


def test_vectorize_crowns_buffers_in_utm_and_filters_boundary():
    poly_4326 = shape(SAMPLE_PLOT["features"][0]["geometry"])
    utm_crs = gpd.GeoSeries([poly_4326], crs="EPSG:4326").estimate_utm_crs()
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    geom_utm = shapely_transform(to_utm.transform, poly_4326)

    minx, miny, maxx, maxy = geom_utm.bounds
    tf = from_origin(minx - 10.0, maxy + 10.0, 0.30, 0.30)
    cx, cy = geom_utm.centroid.x, geom_utm.centroid.y
    in_col = (cx - tf.c) / 0.30 - 0.5
    in_row = (tf.f - cy) / 0.30 - 0.5
    # One inside centroid, one outside top-left buffer
    pred = np.array([[in_col, in_row, 2.0, 0.88], [1.0, 1.0, 1.5, 0.95]], dtype=np.float64)

    dets = vectorize_crowns_to_wgs84(pred, tf, utm_crs, geom_utm)
    assert len(dets) == 1
    d = dets[0]
    assert pytest.approx(d["radius_m"], abs=1e-3) == 2.0
    assert pytest.approx(d["diameter_m"], abs=1e-3) == 4.0
    assert pytest.approx(d["area_m2"], abs=0.02) == math.pi * 4.0
    assert poly_4326.covers(Point(d["lon"], d["lat"]))
    assert d["crown_geojson"]["type"] == "Polygon"
    crown_utm = shapely_transform(to_utm.transform, shape(d["crown_geojson"]))
    assert pytest.approx(crown_utm.area, rel=0.03) == math.pi * 4.0


def test_crown_api_predict_stream_and_gpkg_upload(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "crown_best.pt"
    _save_crown_checkpoint(ckpt, centre_bias=-4.0, r0=1.2, gsd=0.30, crop=160, threshold=0.2, min_dist_m=1.8)
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))

    def fake_crown_maps(img, model, device, crop, r0, batch_size, progress_cb=None):
        if progress_cb:
            progress_cb({"stage": "running_inference", "message": "Inference 1/1 patches", "patches_done": 1, "patches_total": 1})
        h, w, _ = img.shape
        heat = np.zeros((h, w), dtype=np.float32)
        radii = np.full((h, w), 1.5, dtype=np.float32)
        heat[h // 2, w // 2] = 0.92
        heat[h // 2 + 12, w // 2 + 12] = 0.85
        return heat, radii

    monkeypatch.setattr("app.inference.predict_crown_maps", fake_crown_maps)

    with TestClient(app) as client:
        _mock_tile_session(client.app.state.service)

        rh = client.get("/health")
        assert rh.status_code == 200
        assert rh.json()["model_type"] == "crown"

        r = client.post("/predict", json=SAMPLE_PLOT)
        assert r.status_code == 200
        data = r.json()
        assert data["model_type"] == "crown"
        assert data["total_tree_count"] == 2
        assert data["params_used"]["gsd"] == 0.30
        assert data["params_used"]["r0"] == 1.2
        assert data["params_used"]["tile_size"] == 160
        assert data["params_used"]["overlap"] == 80
        assert data["params_used"]["min_dist_m"] == 1.8
        assert pytest.approx(data["params_used"]["threshold"], rel=1e-5) == 0.2
        assert pytest.approx(data["mean_radius_m"], abs=1e-3) == 1.5
        assert pytest.approx(data["mean_diameter_m"], abs=1e-3) == 3.0
        assert pytest.approx(data["total_crown_area_m2"], abs=0.1) == 2 * math.pi * 1.5 * 1.5

        assert len(data["trees"]["features"]) == 2
        assert len(data["crowns"]["features"]) == 2
        t0 = data["trees"]["features"][0]["properties"]
        assert t0["tree_id"] == 1
        assert t0["radius_m"] == 1.5
        assert t0["diameter_m"] == 3.0
        assert data["crowns"]["features"][0]["geometry"]["type"] == "Polygon"

        hm = data["plots"][0]["heatmap"]
        img = Image.open(io.BytesIO(base64.b64decode(hm["image_base64"])))
        assert img.mode == "RGBA"

        # include_crowns=false omits crown polygons while retaining radius attributes on trees
        r_nocrown = client.post("/predict?include_crowns=false", json=SAMPLE_PLOT)
        assert r_nocrown.status_code == 200
        assert len(r_nocrown.json()["crowns"]["features"]) == 0
        assert r_nocrown.json()["trees"]["features"][0]["properties"]["radius_m"] == 1.5

        # Stream endpoint
        with client.stream("POST", "/predict/stream", json=SAMPLE_PLOT) as sresp:
            assert sresp.status_code == 200
            raw_sse = sresp.read().decode("utf-8")
        assert "event: progress" in raw_sse
        assert "event: result" in raw_sse

        # GeoPackage (.gpkg) upload with named layer
        gpkg_path = tmp_path / "fields.gpkg"
        gdf = gpd.GeoDataFrame(
            [{"plot_name": "GPKG Plot"}],
            geometry=[shape(SAMPLE_PLOT["features"][0]["geometry"])],
            crs="EPSG:4326",
        )
        gdf.to_file(gpkg_path, layer="my_fields", driver="GPKG", engine="pyogrio")
        r_gpkg = client.post(
            "/predict/upload?layer=my_fields",
            files={"file": ("fields.gpkg", gpkg_path.read_bytes(), "application/geopackage+sqlite3")},
        )
        assert r_gpkg.status_code == 200
        assert r_gpkg.json()["plots"][0]["properties"]["plot_name"] == "GPKG Plot"
        assert r_gpkg.json()["total_tree_count"] == 2


def test_existing_legacy_dot_checkpoint_still_loads():
    ckpt = Path(__file__).resolve().parent.parent / "checkpoints" / "best.pt"
    if not ckpt.exists():
        pytest.skip("checkpoints/best.pt not present")
    _, meta = load_tree_model(str(ckpt), device="cpu")
    assert meta["model_type"] in ("dot", "crown")


def test_multi_model_discovery_selection_and_shared_cache(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    dot_path = ckpt_dir / "best.pt"
    crown_path = ckpt_dir / "crown_best.pt"

    dot_model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    with torch.no_grad():
        dot_model.segmentation_head[0].weight.zero_()
        dot_model.segmentation_head[0].bias.fill_(-4.6)
    torch.save(
        {"model": dot_model.state_dict(), "thr": 0.35, "min_dist": 6, "zoom": 18, "crop": 256, "metrics": {"f1": 0.8}},
        dot_path,
    )
    _save_crown_checkpoint(crown_path, centre_bias=-4.0, r0=1.2, gsd=0.30, crop=160, threshold=0.2, min_dist_m=1.8)

    app = create_app(
        Settings(
            ckpt_path=str(dot_path),
            checkpoints_dir=str(ckpt_dir),
            device="cpu",
        )
    )

    with TestClient(app) as client:
        mock_get = _mock_tile_session(client.app.state.models)

        rm = client.get("/models")
        assert rm.status_code == 200
        md = rm.json()
        assert md["default_model"] == "crown_best.pt"
        by_name = {m["name"]: m for m in md["models"]}
        assert set(by_name.keys()) == {"best.pt", "crown_best.pt"}
        assert by_name["best.pt"]["model_type"] == "dot"
        assert by_name["crown_best.pt"]["model_type"] == "crown"
        assert by_name["crown_best.pt"]["is_default"] is True

        rh = client.get("/health")
        assert rh.status_code == 200
        assert rh.json()["model_name"] == "crown_best.pt"
        assert rh.json()["available_models"] == ["best.pt", "crown_best.pt"]

        # Default request selects crown_best.pt
        r_crown = client.post("/predict", json=SAMPLE_PLOT)
        assert r_crown.status_code == 200
        assert r_crown.json()["model_name"] == "crown_best.pt"
        assert r_crown.json()["model_type"] == "crown"
        assert r_crown.json()["params_used"]["model_name"] == "crown_best.pt"
        tile_calls = lambda: sum(1 for c in mock_get.call_args_list if "identify" not in str(c.args[0]))
        calls_after_crown = tile_calls()
        assert calls_after_crown > 0

        # Explicit query param selects legacy best.pt and reuses warm tile cache
        r_dot = client.post("/predict?model=best.pt", json=SAMPLE_PLOT)
        assert r_dot.status_code == 200
        assert r_dot.json()["model_name"] == "best.pt"
        assert r_dot.json()["model_type"] == "dot"
        assert r_dot.json()["params_used"]["model_name"] == "best.pt"
        assert r_dot.json()["crowns"]["features"] == []
        assert tile_calls() == calls_after_crown

        # JSON body selection also works
        r_body = client.post("/predict", json={"geojson": SAMPLE_PLOT, "model": "best.pt"})
        assert r_body.status_code == 200
        assert r_body.json()["model_name"] == "best.pt"

        # Unknown model name returns 404
        r_missing = client.post("/predict?model=nope.pt", json=SAMPLE_PLOT)
        assert r_missing.status_code == 404


def test_esri_imagery_metadata_parsing_cache_and_api(tmp_path: Path):
    from app.tiles import TileCache, fetch_esri_metadata

    calls = {"identify": 0}
    session = MagicMock()
    png_bytes = _make_png_bytes()

    def fake_get(url, timeout=30.0, **kwargs):
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        if "identify" in url:
            calls["identify"] += 1
            resp.json.return_value = {
                "results": [
                    {
                        "layerId": 0,
                        "attributes": {
                            "DATE (YYYYMMDD)": "20260108",
                            "RESOLUTION (M)": "0.5",
                            "DESCRIPTION": "WV02",
                            "SOURCE": "Vantor",
                            "SOURCE_INFO": "Vivid Advanced",
                            "MinMapLevel": "12",
                            "MaxMapLevel": "19",
                            "DrawOrder": "80",
                        },
                    }
                ]
            }
        else:
            resp.content = png_bytes
        return resp

    session.get.side_effect = fake_get
    cache = TileCache(max_entries=16)
    tile_url = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}?blankTile=false"

    m1 = fetch_esri_metadata(77.5904, 12.9704, 18, tile_url, session, cache)
    assert m1 == {
        "imagery_date": "2026-01-08",
        "imagery_resolution_m": 0.5,
        "imagery_source": "Vantor (Vivid Advanced)",
        "imagery_sensor": "WV02",
        "max_map_level": 19,
    }
    assert calls["identify"] == 1
    # Cached hit for nearby point
    m2 = fetch_esri_metadata(77.59041, 12.97041, 18, tile_url, session, cache)
    assert m2 == m1
    assert calls["identify"] == 1

    # End-to-end API surface check
    ckpt = tmp_path / "crown_best.pt"
    _save_crown_checkpoint(ckpt, centre_bias=-4.0)
    app = create_app(Settings(ckpt_path=str(ckpt), device="cpu"))
    with TestClient(app) as client:
        client.app.state.models.session.get = fake_get
        r = client.post("/predict", json=SAMPLE_PLOT)
        assert r.status_code == 200
        data = r.json()
        p0 = data["plots"][0]
        assert p0["imagery_date"] == "2026-01-08"
        assert p0["imagery_resolution_m"] == 0.5
        assert p0["imagery_source"] == "Vantor (Vivid Advanced)"
        assert p0["imagery_sensor"] == "WV02"
        assert p0["max_map_level"] == 19
        poly_props = data["polygons"]["features"][0]["properties"]
        assert poly_props["imagery_date"] == "2026-01-08"
        assert poly_props["imagery_sensor"] == "WV02"
