"""Tree detection model loading and dual-mode inference (crown circle U-Net + legacy dot U-Net)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import threading
from typing import Any, Callable

import geopandas as gpd
import numpy as np
from pyproj import Transformer
import rasterio
import requests
from requests.adapters import HTTPAdapter
import segmentation_models_pytorch as smp
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.prepared import prep
from skimage.feature import peak_local_max
import torch

from app.config import Settings
from app.crown import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    detect_crowns,
    predict_crown_maps,
    vectorize_crowns_to_wgs84,
)
from app.tiles import (
    ORIGIN,
    TileCache,
    fetch_esri_bounds,
    fetch_esri_metadata,
    fetch_utm_rgb_grid,
    render_heatmap_png,
)

_TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_TO_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

__all__ = [
    "ORIGIN",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "TileCache",
    "fetch_esri_bounds",
    "render_heatmap_png",
    "predict_heatmap",
    "load_tree_model",
    "PolygonPrediction",
    "TreeDetectorService",
    "resolve_device",
    "_TO_3857",
    "_TO_4326",
    "_to_builtin",
]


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


def _detect_num_classes(state_dict: dict[str, Any], meta: dict[str, Any]) -> int:
    head_w = state_dict.get("segmentation_head.0.weight")
    if head_w is not None and hasattr(head_w, "shape") and len(head_w.shape) >= 1:
        return int(head_w.shape[0])
    head_b = state_dict.get("segmentation_head.0.bias")
    if head_b is not None and hasattr(head_b, "shape") and len(head_b.shape) >= 1:
        return int(head_b.shape[0])
    return 2 if ("r0" in meta or "gsd" in meta) else 1


def load_tree_model(ckpt_path: str, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load either the 2-channel crown U-Net or legacy 1-channel dot U-Net from a checkpoint."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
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

    num_classes = _detect_num_classes(state_dict, meta)
    if num_classes not in (1, 2):
        raise ValueError(f"Unsupported checkpoint output channels: {num_classes} (expected 1 or 2).")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
        activation=None,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    meta["num_classes"] = num_classes
    meta["model_type"] = "crown" if num_classes == 2 else "dot"
    return model, meta


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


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
    """Run Hanning-blended sliding-window inference for the legacy 1-channel dot U-Net."""
    if not (0 <= overlap < tile_size):
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size}).")

    h, w, _ = img.shape
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    ph, pw, _ = padded.shape

    stride = tile_size - overlap
    coords = [(y, x) for y in _tile_starts(ph, tile_size, stride) for x in _tile_starts(pw, tile_size, stride)]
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

    return (prob_sum / np.maximum(weight_sum, 1e-6))[:h, :w]


@dataclass
class PolygonPrediction:
    poly_id: int
    tree_count: int
    detections: list[dict[str, Any]] = field(default_factory=list)
    mean_radius_m: float | None = None
    mean_diameter_m: float | None = None
    total_crown_area_m2: float | None = None
    imagery_date: str | None = None
    imagery_resolution_m: float | None = None
    imagery_source: str | None = None
    imagery_sensor: str | None = None
    max_map_level: int | None = None
    heatmap_base64: str | None = None
    heatmap_bounds_4326: list[float] | None = None
    heatmap_width: int | None = None
    heatmap_height: int | None = None


class TreeDetectorService:
    """Thread-safe inference service managing a loaded model and shared tile cache."""

    def __init__(
        self,
        settings: Settings,
        ckpt_path: str | None = None,
        model_name: str | None = None,
        session: requests.Session | None = None,
        tile_cache: TileCache | None = None,
    ):
        self.settings = settings
        self.ckpt_path = ckpt_path or settings.ckpt_path
        self.model_name = model_name or os.path.basename(self.ckpt_path)
        self.device = resolve_device(settings.device)
        self.model: torch.nn.Module | None = None
        self.meta: dict[str, Any] = {}
        self.load_error: str | None = None
        if session is None:
            self.session = requests.Session()
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            self.session.mount("https://", adapter)
            self.session.mount("http://", adapter)
            self._owns_session = True
        else:
            self.session = session
            self._owns_session = False
        self.tile_cache = tile_cache if tile_cache is not None else TileCache(max_entries=settings.tile_cache_size)
        self._infer_lock = threading.Lock()
        self._load_model_if_present()

    def close(self) -> None:
        if self._owns_session:
            self.session.close()

    def _load_model_if_present(self) -> None:
        try:
            self.model, self.meta = load_tree_model(self.ckpt_path, device=self.device)
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.meta = {}
            self.load_error = str(exc)

    def reload_model(self) -> None:
        """Reload the checkpoint from disk (auto-detects dot vs crown model)."""
        with self._infer_lock:
            self._load_model_if_present()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    @property
    def model_type(self) -> str | None:
        return self.meta.get("model_type") if self.model is not None else None

    def default_zoom(self) -> int:
        return int(self.meta.get("zoom", self.settings.default_zoom))

    def default_threshold(self) -> float:
        metrics = self.meta.get("metrics")
        if isinstance(metrics, dict) and metrics.get("threshold") is not None:
            return float(metrics["threshold"])
        if self.meta.get("thr") is not None:
            return float(self.meta["thr"])
        return self.settings.default_threshold

    def default_tile_size(self) -> int:
        fallback = 160 if self.model_type == "crown" else self.settings.tile_size
        return int(self.meta.get("crop", fallback))

    def default_gsd(self) -> float:
        return float(self.meta.get("gsd", self.settings.default_gsd))

    def default_r0(self) -> float:
        return float(self.meta.get("r0", 1.189))

    def default_min_dist_m(self) -> float:
        if self.model_type == "crown" and self.meta.get("min_dist") is not None:
            return float(self.meta["min_dist"])
        return 1.8 if self.model_type == "crown" else self.settings.default_min_dist_m

    def _predict_single_crown(
        self,
        idx: int,
        total_plots: int,
        geom_4326: BaseGeometry,
        zoom_val: int,
        thr_val: float,
        gsd_val: float,
        r0_val: float,
        crop_val: int,
        md_m: float,
        buf_m: float,
        include_heatmap: bool,
        include_crowns: bool,
        max_dim: int,
        emit: Callable[[dict[str, Any]], None],
    ) -> PolygonPrediction:
        utm_crs = gpd.GeoSeries([geom_4326], crs="EPSG:4326").estimate_utm_crs()
        to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
        geom_utm = shapely_transform(to_utm.transform, geom_4326)

        def plot_cb(payload: dict[str, Any]) -> None:
            emit(
                {
                    **payload,
                    "plot_index": idx + 1,
                    "plot_total": total_plots,
                    "message": f"Plot {idx + 1}/{total_plots}: {payload['message']}",
                }
            )

        img, tf, valid_mask = fetch_utm_rgb_grid(
            bounds_utm=geom_utm.buffer(buf_m).bounds,
            utm_crs=utm_crs,
            gsd=gsd_val,
            zoom=zoom_val,
            tile_url=self.settings.esri_tile_url,
            session=self.session,
            tile_cache=self.tile_cache,
            max_tiles=self.settings.max_tiles,
            max_pixels=self.settings.default_max_pixels,
            timeout_s=self.settings.request_timeout_s,
            progress_cb=plot_cb,
        )
        centroid_4326 = geom_4326.centroid
        img_meta = fetch_esri_metadata(
            lon=float(centroid_4326.x),
            lat=float(centroid_4326.y),
            zoom=zoom_val,
            tile_url=self.settings.esri_tile_url,
            session=self.session,
            tile_cache=self.tile_cache,
        ) or {}

        with self._infer_lock:
            heat, radii = predict_crown_maps(
                img=img,
                model=self.model,
                device=self.device,
                crop=crop_val,
                r0=r0_val,
                batch_size=min(self.settings.batch_size, 8),
                progress_cb=plot_cb,
            )

        emit(
            {
                "stage": "detecting_trees",
                "message": f"Plot {idx + 1}/{total_plots}: Detecting tree crowns inside polygon...",
                "plot_index": idx + 1,
                "plot_total": total_plots,
            }
        )
        pred = detect_crowns(heat, radii, thr_val, valid_mask, gsd=gsd_val, min_dist_m=md_m)
        detections = vectorize_crowns_to_wgs84(pred, tf, utm_crs, geom_utm)
        if not include_crowns:
            for d in detections:
                d.pop("crown_geojson", None)

        mean_r = round(float(np.mean([d["radius_m"] for d in detections])), 3) if detections else None
        mean_d = round(2.0 * mean_r, 3) if mean_r is not None else None
        total_area = round(float(sum(d["area_m2"] for d in detections)), 2) if detections else 0.0

        b64 = bounds_4326 = out_w = out_h = None
        if include_heatmap:
            emit(
                {
                    "stage": "rendering_heatmap",
                    "message": f"Plot {idx + 1}/{total_plots}: Encoding centre heatmap overlay...",
                    "plot_index": idx + 1,
                    "plot_total": total_plots,
                }
            )
            b64, bounds_4326, out_w, out_h = render_heatmap_png(
                heatmap=heat,
                tf=tf,
                geom=geom_utm,
                src_crs=utm_crs,
                max_dim=max_dim,
            )

        emit(
            {
                "stage": "plot_done",
                "message": f"Plot {idx + 1}/{total_plots}: Detected {len(detections)} tree crown(s).",
                "plot_index": idx + 1,
                "plot_total": total_plots,
                "poly_id": idx,
                "tree_count": len(detections),
            }
        )
        return PolygonPrediction(
            poly_id=idx,
            tree_count=len(detections),
            detections=detections,
            mean_radius_m=mean_r,
            mean_diameter_m=mean_d,
            total_crown_area_m2=total_area,
            imagery_date=img_meta.get("imagery_date"),
            imagery_resolution_m=img_meta.get("imagery_resolution_m"),
            imagery_source=img_meta.get("imagery_source"),
            imagery_sensor=img_meta.get("imagery_sensor"),
            max_map_level=img_meta.get("max_map_level"),
            heatmap_base64=b64,
            heatmap_bounds_4326=bounds_4326,
            heatmap_width=out_w,
            heatmap_height=out_h,
        )

    def _predict_single_dot(
        self,
        idx: int,
        total_plots: int,
        geom_3857: BaseGeometry,
        lat: float,
        zoom_val: int,
        thr_val: float,
        tile_size: int,
        min_dist_m: float | None,
        min_dist_px: int | None,
        buf_m: float,
        include_heatmap: bool,
        max_dim: int,
        emit: Callable[[dict[str, Any]], None],
    ) -> PolygonPrediction:
        cos_lat = max(0.1, math.cos(math.radians(lat)))
        buf_bounds = geom_3857.buffer(buf_m / cos_lat).bounds

        def plot_cb(payload: dict[str, Any]) -> None:
            emit(
                {
                    **payload,
                    "plot_index": idx + 1,
                    "plot_total": total_plots,
                    "message": f"Plot {idx + 1}/{total_plots}: {payload['message']}",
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
            progress_cb=plot_cb,
        )
        centroid_3857 = geom_3857.centroid
        clon, clat = _TO_4326.transform(float(centroid_3857.x), float(centroid_3857.y))
        img_meta = fetch_esri_metadata(
            lon=float(clon),
            lat=float(clat),
            zoom=zoom_val,
            tile_url=self.settings.esri_tile_url,
            session=self.session,
            tile_cache=self.tile_cache,
        ) or {}

        with self._infer_lock:
            heatmap = predict_heatmap(
                img=img,
                model=self.model,
                device=self.device,
                tile_size=tile_size,
                overlap=self.settings.overlap,
                batch_size=self.settings.batch_size,
                progress_cb=plot_cb,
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

        peaks = peak_local_max(heatmap, min_distance=md_px, threshold_abs=thr_val, exclude_border=False)
        detections: list[dict[str, Any]] = []
        if len(peaks) > 0:
            rows, cols = peaks[:, 0], peaks[:, 1]
            valid_px = img[rows, cols].sum(axis=1) > 0
            rows, cols = rows[valid_px], cols[valid_px]
            if len(rows) > 0:
                xs, ys = rasterio.transform.xy(tf, rows, cols, offset="center")
                scores = heatmap[rows, cols]
                prepared_poly = prep(geom_3857)
                in_xs, in_ys, in_sc = [], [], []
                for x, y, sc in zip(xs, ys, scores):
                    if prepared_poly.covers(Point(x, y)):
                        in_xs.append(float(x))
                        in_ys.append(float(y))
                        in_sc.append(float(sc))
                if in_xs:
                    lons, lats = _TO_4326.transform(in_xs, in_ys)
                    detections = [
                        {"lon": float(lo), "lat": float(la), "score": round(float(sc), 5)}
                        for lo, la, sc in zip(lons, lats, in_sc)
                    ]

        b64 = bounds_4326 = out_w = out_h = None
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
                heatmap=heatmap, tf=tf, geom=geom_3857, src_crs="EPSG:3857", max_dim=max_dim
            )

        emit(
            {
                "stage": "plot_done",
                "message": f"Plot {idx + 1}/{total_plots}: Detected {len(detections)} trees.",
                "plot_index": idx + 1,
                "plot_total": total_plots,
                "poly_id": idx,
                "tree_count": len(detections),
            }
        )
        return PolygonPrediction(
            poly_id=idx,
            tree_count=len(detections),
            detections=detections,
            imagery_date=img_meta.get("imagery_date"),
            imagery_resolution_m=img_meta.get("imagery_resolution_m"),
            imagery_source=img_meta.get("imagery_source"),
            imagery_sensor=img_meta.get("imagery_sensor"),
            max_map_level=img_meta.get("max_map_level"),
            heatmap_base64=b64,
            heatmap_bounds_4326=bounds_4326,
            heatmap_width=out_w,
            heatmap_height=out_h,
        )

    def predict_polygons(
        self,
        geoms_4326: list[BaseGeometry] | None = None,
        geoms_3857: list[BaseGeometry] | None = None,
        centres_lat: list[float] | None = None,
        zoom: int | None = None,
        threshold: float | None = None,
        min_dist_m: float | None = None,
        min_dist_px: int | None = None,
        gsd: float | None = None,
        buffer_m: float | None = None,
        include_heatmap: bool = True,
        include_crowns: bool = True,
        heatmap_max_dim: int | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[PolygonPrediction]:
        """Run tree detection for each polygon using the loaded crown or dot checkpoint."""
        if self.model is None:
            raise RuntimeError(
                f"Model '{self.model_name}' is not loaded ({self.load_error or 'missing checkpoint'}). "
                f"Place your checkpoint at {self.ckpt_path} and restart or POST /reload."
            )

        if geoms_4326 is None:
            if geoms_3857 is None:
                raise ValueError("Either geoms_4326 or geoms_3857 must be provided.")
            geoms_4326 = [shapely_transform(_TO_4326.transform, g) for g in geoms_3857]
        if geoms_3857 is None:
            geoms_3857 = [shapely_transform(_TO_3857.transform, g) for g in geoms_4326]
        if centres_lat is None:
            centres_lat = [float(g.centroid.y) for g in geoms_4326]

        zoom_val = zoom if zoom is not None else self.default_zoom()
        thr_val = threshold if threshold is not None else self.default_threshold()
        tile_size = self.default_tile_size()
        buf_m = buffer_m if buffer_m is not None else self.settings.buffer_m
        max_dim = heatmap_max_dim if heatmap_max_dim is not None else self.settings.heatmap_max_dim
        total_plots = len(geoms_4326)

        def emit(event: dict[str, Any]) -> None:
            if progress_cb:
                progress_cb(event)

        emit(
            {
                "stage": "starting",
                "message": f"Starting {self.model_type} model ({self.model_name}) for {total_plots} plot(s) on {self.device}...",
                "plot_index": 0,
                "plot_total": total_plots,
                "model_name": self.model_name,
                "model_type": self.model_type,
            }
        )

        results: list[PolygonPrediction] = []
        if self.model_type == "crown":
            gsd_val = gsd if gsd is not None else self.default_gsd()
            r0_val = self.default_r0()
            md_m = (
                float(min_dist_m)
                if min_dist_m is not None
                else float(min_dist_px) * gsd_val
                if min_dist_px is not None
                else self.default_min_dist_m()
            )
            for idx, g4326 in enumerate(geoms_4326):
                results.append(
                    self._predict_single_crown(
                        idx, total_plots, g4326, zoom_val, thr_val, gsd_val, r0_val,
                        tile_size, md_m, buf_m, include_heatmap, include_crowns, max_dim, emit,
                    )
                )
        else:
            for idx, (g3857, lat) in enumerate(zip(geoms_3857, centres_lat)):
                results.append(
                    self._predict_single_dot(
                        idx, total_plots, g3857, lat, zoom_val, thr_val, tile_size,
                        min_dist_m, min_dist_px, buf_m, include_heatmap, max_dim, emit,
                    )
                )
        return results
