"""Tree detection model loading, tile fetching, heatmap inference, and peak extraction."""

from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import math
import os
import threading
import time
from typing import Any, Callable

import cv2
import matplotlib
import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
import requests
from requests.adapters import HTTPAdapter
import segmentation_models_pytorch as smp
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep
from skimage.feature import peak_local_max
import torch

from app.config import Settings

ORIGIN = 20037508.342789244
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Precompute a 256-entry RGB lookup table for fast magma colorization without pyplot overhead.
_MAGMA_CMAP = matplotlib.colormaps["magma"]
_MAGMA_RGB_LUT = (_MAGMA_CMAP(np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint8)

_TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_TO_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


def resolve_device(preferred: str = "") -> str:
    """Pick an explicit device or the fastest available backend (cuda -> mps -> cpu)."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_builtin(value: Any) -> Any:
    """Convert numpy/torch scalar values into plain JSON-serializable Python types."""
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def load_tree_model(ckpt_path: str, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the trained ResNet-34 U-Net and any metadata saved in the checkpoint."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state_dict = ckpt[key]
                break
        else:
            state_dict = ckpt
        meta = {
            k: _to_builtin(v)
            for k, v in ckpt.items()
            if k not in ("model", "model_state_dict", "state_dict", "optimizer", "opt", "sched", "scaler")
        }
    else:
        state_dict = ckpt
        meta = {}

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, meta


class TileCache:
    """Bounded, thread-safe LRU cache for XYZ satellite tiles."""

    def __init__(self, max_entries: int = 2048):
        self.max_entries = max(0, max_entries)
        self._data: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[int, int, int]) -> np.ndarray | None:
        if self.max_entries == 0:
            return None
        with self._lock:
            tile = self._data.get(key)
            if tile is not None:
                self._data.move_to_end(key)
            return tile

    def put(self, key: tuple[int, int, int], value: np.ndarray) -> None:
        if self.max_entries == 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def fetch_esri_bounds(
    bounds_3857: tuple[float, float, float, float],
    zoom: int,
    tile_url: str,
    session: requests.Session,
    tile_cache: TileCache,
    max_tiles: int = 1500,
    timeout_s: float = 30.0,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, Affine, float]:
    """Fetch and stitch Esri World Imagery tiles covering EPSG:3857 bounds."""
    res = 2 * ORIGIN / 256 / (2**zoom)
    ts = 256 * res
    minx, miny, maxx, maxy = bounds_3857

    x0 = math.floor((minx + ORIGIN) / ts)
    x1 = math.floor((maxx + ORIGIN) / ts)
    y0 = math.floor((ORIGIN - maxy) / ts)
    y1 = math.floor((ORIGIN - miny) / ts)

    xys = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    total_tiles = len(xys)
    if total_tiles > max_tiles:
        raise ValueError(
            f"Polygon bounding box requires {total_tiles} tiles (limit={max_tiles}). "
            "Split the area into smaller plots or lower zoom."
        )

    if progress_cb:
        progress_cb(
            {
                "stage": "fetching_imagery",
                "message": f"Fetching {total_tiles} satellite tile(s) at zoom {zoom}...",
                "tiles_done": 0,
                "tiles_total": total_tiles,
            }
        )

    def get_tile(xy: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray]:
        cache_key = (zoom, xy[0], xy[1])
        cached = tile_cache.get(cache_key)
        if cached is not None:
            return xy, cached

        url = tile_url.format(z=zoom, x=xy[0], y=xy[1])
        last_err = "unknown error"
        for attempt in range(5):
            try:
                kwargs: dict[str, Any] = {"timeout": timeout_s}
                if attempt > 0:
                    kwargs["headers"] = {"Connection": "close"}
                resp = session.get(url, **kwargs)
                if resp.ok:
                    arr = np.array(Image.open(io.BytesIO(resp.content)).convert("RGB"), dtype=np.uint8)
                    tile_cache.put(cache_key, arr)
                    return xy, arr
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code == 404:
                    break
            except (requests.RequestException, OSError) as exc:
                last_err = str(exc)

            time.sleep(min(4.0, 0.35 * (2**attempt)))

        raise RuntimeError(f"Failed fetching Esri tile {xy} at zoom {zoom} ({last_err}).")

    img = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), dtype=np.uint8)
    step_every = max(1, total_tiles // 20)
    with ThreadPoolExecutor(max_workers=min(8, max(1, total_tiles))) as executor:
        for done_idx, ((x, y), tile) in enumerate(executor.map(get_tile, xys), start=1):
            img[(y - y0) * 256 : (y - y0 + 1) * 256, (x - x0) * 256 : (x - x0 + 1) * 256] = tile
            if progress_cb and (done_idx == total_tiles or done_idx % step_every == 0):
                progress_cb(
                    {
                        "stage": "fetching_imagery",
                        "message": f"Fetched {done_idx}/{total_tiles} satellite tiles",
                        "tiles_done": done_idx,
                        "tiles_total": total_tiles,
                    }
                )

    tf = from_origin(x0 * ts - ORIGIN, ORIGIN - y0 * ts, res, res)
    return img, tf, res


@torch.inference_mode()
def predict_heatmap(
    img: np.ndarray,
    model: torch.nn.Module,
    device: str,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 16,
    use_imagenet_norm: bool = True,
    apply_sigmoid: bool = True,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> np.ndarray:
    """Run Hanning-blended sliding-window U-Net inference on an RGB uint8 image."""
    if not (0 <= overlap < tile_size):
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size}).")

    h, w, _ = img.shape
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    ph, pw, _ = padded.shape

    stride = tile_size - overlap
    ys = _tile_starts(ph, tile_size, stride)
    xs = _tile_starts(pw, tile_size, stride)
    coords = [(y, x) for y in ys for x in xs]
    total_patches = len(coords)

    if progress_cb:
        progress_cb(
            {
                "stage": "running_inference",
                "message": f"Running U-Net inference on {total_patches} patch(es)...",
                "patches_done": 0,
                "patches_total": total_patches,
            }
        )

    w1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    w2d = np.outer(w1d, w1d)

    prob_sum = np.zeros((ph, pw), dtype=np.float32)
    weight_sum = np.zeros((ph, pw), dtype=np.float32)

    use_cuda_amp = device.startswith("cuda")
    for i in range(0, total_patches, batch_size):
        batch_coords = coords[i : i + batch_size]
        patches = np.stack(
            [padded[y : y + tile_size, x : x + tile_size] for y, x in batch_coords]
        ).astype(np.float32)
        patches /= 255.0
        if use_imagenet_norm:
            patches = (patches - IMAGENET_MEAN) / IMAGENET_STD

        tensor = torch.from_numpy(patches.transpose(0, 3, 1, 2)).to(device, non_blocking=use_cuda_amp)
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            out = model(tensor)
            if apply_sigmoid:
                out = torch.sigmoid(out)
        preds = out[:, 0].float().cpu().numpy()

        for (y, x), pred in zip(batch_coords, preds):
            prob_sum[y : y + tile_size, x : x + tile_size] += pred * w2d
            weight_sum[y : y + tile_size, x : x + tile_size] += w2d

        if progress_cb:
            done_patches = min(total_patches, i + len(batch_coords))
            progress_cb(
                {
                    "stage": "running_inference",
                    "message": f"Inference {done_patches}/{total_patches} patches",
                    "patches_done": done_patches,
                    "patches_total": total_patches,
                }
            )

    heatmap = prob_sum / np.maximum(weight_sum, 1e-6)
    return heatmap[:h, :w]


def render_heatmap_png(
    heatmap: np.ndarray,
    tf: Affine,
    geom_3857: BaseGeometry,
    max_dim: int = 1024,
    alpha_floor: float = 0.05,
) -> tuple[str, list[float], int, int]:
    """Crop the probability heatmap to the polygon bounds and encode as a transparent magma PNG."""
    h, w = heatmap.shape
    raw_win = from_bounds(*geom_3857.bounds, transform=tf)
    col_off = max(0, int(math.floor(raw_win.col_off)))
    row_off = max(0, int(math.floor(raw_win.row_off)))
    col_end = min(w, int(math.ceil(raw_win.col_off + raw_win.width)))
    row_end = min(h, int(math.ceil(raw_win.row_off + raw_win.height)))

    crop_w = max(1, col_end - col_off)
    crop_h = max(1, row_end - row_off)
    win = Window(col_off, row_off, crop_w, crop_h)
    crop_tf = rasterio.windows.transform(win, tf)
    crop_heat = np.clip(heatmap[row_off : row_off + crop_h, col_off : col_off + crop_w], 0.0, 1.0)

    mask = rasterize(
        [(geom_3857, 1)],
        out_shape=(crop_h, crop_w),
        transform=crop_tf,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)

    masked_heat = np.where(mask, crop_heat, 0.0)
    if max(crop_h, crop_w) > max_dim:
        scale = max_dim / float(max(crop_h, crop_w))
        out_w = max(1, int(round(crop_w * scale)))
        out_h = max(1, int(round(crop_h * scale)))
        masked_heat = cv2.resize(masked_heat, (out_w, out_h), interpolation=cv2.INTER_AREA)
        mask_u8 = cv2.resize(mask.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask = mask_u8.astype(bool)
    else:
        out_w, out_h = crop_w, crop_h

    idx = np.clip((masked_heat * 255.0).round().astype(np.int32), 0, 255)
    rgb = _MAGMA_RGB_LUT[idx]

    alpha = np.where(
        mask & (masked_heat >= alpha_floor),
        np.clip(masked_heat * 235.0, 40.0, 235.0),
        0.0,
    ).astype(np.uint8)

    rgba = np.dstack([rgb, alpha])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    west_3857, north_3857 = crop_tf * (0, 0)
    east_3857, south_3857 = crop_tf * (crop_w, crop_h)
    west, south, east, north = transform_bounds(
        "EPSG:3857", "EPSG:4326", west_3857, south_3857, east_3857, north_3857
    )
    return encoded, [float(west), float(south), float(east), float(north)], out_w, out_h


@dataclass
class PolygonPrediction:
    poly_id: int
    tree_count: int
    trees_4326: list[tuple[float, float, float]]  # (lon, lat, score)
    heatmap_base64: str | None
    heatmap_bounds_4326: list[float] | None
    heatmap_width: int | None
    heatmap_height: int | None


class TreeDetectorService:
    """Thread-safe inference service managing a loaded model and shared tile cache."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.model: torch.nn.Module | None = None
        self.meta: dict[str, Any] = {}
        self.load_error: str | None = None
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.tile_cache = TileCache(max_entries=settings.tile_cache_size)
        self._infer_lock = threading.Lock()
        self._load_model_if_present()

    def _load_model_if_present(self) -> None:
        try:
            self.model, self.meta = load_tree_model(self.settings.ckpt_path, device=self.device)
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.meta = {}
            self.load_error = str(exc)

    def reload_model(self) -> None:
        """Reload the checkpoint from disk (useful after dropping in best.pt)."""
        with self._infer_lock:
            self._load_model_if_present()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def default_zoom(self) -> int:
        return int(self.meta.get("zoom", self.settings.default_zoom))

    def default_threshold(self) -> float:
        return float(self.meta.get("thr", self.settings.default_threshold))

    def default_tile_size(self) -> int:
        return int(self.meta.get("crop", self.settings.tile_size))

    def predict_polygons(
        self,
        geoms_3857: list[BaseGeometry],
        centres_lat: list[float],
        zoom: int | None = None,
        threshold: float | None = None,
        min_dist_m: float | None = None,
        min_dist_px: int | None = None,
        buffer_m: float | None = None,
        include_heatmap: bool = True,
        heatmap_max_dim: int | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[PolygonPrediction]:
        """Run tree detection and heatmap generation for each polygon."""
        if self.model is None:
            raise RuntimeError(
                f"Model is not loaded ({self.load_error or 'missing checkpoint'}). "
                f"Place your checkpoint at {self.settings.ckpt_path} and restart or POST /reload."
            )

        zoom_val = zoom if zoom is not None else self.default_zoom()
        thr_val = threshold if threshold is not None else self.default_threshold()
        tile_size = self.default_tile_size()
        buf_m = buffer_m if buffer_m is not None else self.settings.buffer_m
        max_dim = heatmap_max_dim if heatmap_max_dim is not None else self.settings.heatmap_max_dim
        total_plots = len(geoms_3857)

        def emit(event: dict[str, Any]) -> None:
            if progress_cb:
                progress_cb(event)

        emit(
            {
                "stage": "starting",
                "message": f"Starting analysis for {total_plots} plot(s) on {self.device}...",
                "plot_index": 0,
                "plot_total": total_plots,
            }
        )

        results: list[PolygonPrediction] = []
        for idx, (geom_3857, lat) in enumerate(zip(geoms_3857, centres_lat)):
            cos_lat = max(0.1, math.cos(math.radians(lat)))
            buf_bounds = geom_3857.buffer(buf_m / cos_lat).bounds

            def plot_cb(payload: dict[str, Any], plot_i: int = idx) -> None:
                emit(
                    {
                        **payload,
                        "plot_index": plot_i + 1,
                        "plot_total": total_plots,
                        "message": f"Plot {plot_i + 1}/{total_plots}: {payload['message']}",
                    }
                )

            img, tf, res = fetch_esri_bounds(
                bounds_3857=buf_bounds,
                zoom=zoom_val,
                tile_url=self.settings.esri_tile_url,
                session=self.session,
                tile_cache=self.tile_cache,
                max_tiles=self.settings.max_tiles,
                timeout_s=self.settings.request_timeout_s,
                progress_cb=plot_cb if progress_cb else None,
            )

            with self._infer_lock:
                heatmap = predict_heatmap(
                    img=img,
                    model=self.model,
                    device=self.device,
                    tile_size=tile_size,
                    overlap=self.settings.overlap,
                    batch_size=self.settings.batch_size,
                    progress_cb=plot_cb if progress_cb else None,
                )

            emit(
                {
                    "stage": "detecting_trees",
                    "message": f"Plot {idx + 1}/{total_plots}: Detecting tree peaks inside polygon...",
                    "plot_index": idx + 1,
                    "plot_total": total_plots,
                }
            )

            gsd = res * cos_lat
            if min_dist_px is not None:
                md_px = max(1, int(min_dist_px))
            elif min_dist_m is not None:
                md_px = max(1, int(round(min_dist_m / gsd)))
            elif "min_dist" in self.meta:
                md_px = max(1, int(self.meta["min_dist"]))
            else:
                md_px = max(1, int(round(self.settings.default_min_dist_m / gsd)))

            peaks = peak_local_max(
                heatmap,
                min_distance=md_px,
                threshold_abs=thr_val,
                exclude_border=False,
            )

            trees_4326: list[tuple[float, float, float]] = []
            if len(peaks) > 0:
                rows, cols = peaks[:, 0], peaks[:, 1]
                valid_px = img[rows, cols].sum(axis=1) > 0
                rows, cols = rows[valid_px], cols[valid_px]

                if len(rows) > 0:
                    xs, ys = rasterio.transform.xy(tf, rows, cols, offset="center")
                    scores = heatmap[rows, cols]
                    prepared_poly = prep(geom_3857)
                    inside_xs: list[float] = []
                    inside_ys: list[float] = []
                    inside_scores: list[float] = []

                    for x, y, sc in zip(xs, ys, scores):
                        if prepared_poly.covers(Point(x, y)):
                            inside_xs.append(float(x))
                            inside_ys.append(float(y))
                            inside_scores.append(float(sc))

                    if inside_xs:
                        lons, lats = _TO_4326.transform(inside_xs, inside_ys)
                        trees_4326 = list(zip(lons, lats, inside_scores))

            if include_heatmap:
                emit(
                    {
                        "stage": "rendering_heatmap",
                        "message": f"Plot {idx + 1}/{total_plots}: Encoding heatmap overlay...",
                        "plot_index": idx + 1,
                        "plot_total": total_plots,
                    }
                )
                b64, bounds_4326, out_w, out_h = render_heatmap_png(
                    heatmap=heatmap,
                    tf=tf,
                    geom_3857=geom_3857,
                    max_dim=max_dim,
                )
            else:
                b64, bounds_4326, out_w, out_h = None, None, None, None

            emit(
                {
                    "stage": "plot_done",
                    "message": f"Plot {idx + 1}/{total_plots}: Detected {len(trees_4326)} trees.",
                    "plot_index": idx + 1,
                    "plot_total": total_plots,
                    "poly_id": idx,
                    "tree_count": len(trees_4326),
                }
            )

            results.append(
                PolygonPrediction(
                    poly_id=idx,
                    tree_count=len(trees_4326),
                    trees_4326=trees_4326,
                    heatmap_base64=b64,
                    heatmap_bounds_4326=bounds_4326,
                    heatmap_width=out_w,
                    heatmap_height=out_h,
                )
            )

        return results
