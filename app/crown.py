"""Dual-head tree crown inference, Euclidean-disk peak detection, and UTM circle vectorization."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
from pyproj import Transformer
from rasterio.transform import Affine
from scipy.ndimage import label, maximum_filter, maximum_position
from shapely.geometry import Point, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.prepared import prep
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _crown_tile_starts(length: int, crop: int) -> list[int]:
    if length <= crop:
        return [0]
    return sorted(set(range(0, length - crop + 1, crop // 2)) | {length - crop})


@torch.inference_mode()
def predict_crown_maps(
    img: np.ndarray,
    model: torch.nn.Module,
    device: str,
    crop: int = 160,
    r0: float = 1.189,
    batch_size: int = 8,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run symmetric-padded, Hanning-blended sliding-window inference for centre heatmap + radius map (m)."""
    h, w, _ = img.shape
    pad = crop // 4
    padded = np.pad(
        img,
        ((pad, pad + max(0, crop - h)), (pad, pad + max(0, crop - w)), (0, 0)),
        mode="symmetric",
    )
    ph, pw, _ = padded.shape
    coords = [(i, j) for i in _crown_tile_starts(ph, crop) for j in _crown_tile_starts(pw, crop)]
    total_patches = len(coords)

    if progress_cb:
        progress_cb(
            {
                "stage": "running_inference",
                "message": f"Running crown U-Net on {total_patches} patch(es)...",
                "patches_done": 0,
                "patches_total": total_patches,
            }
        )

    w1d = np.hanning(crop + 2)[1:-1].astype(np.float32)
    win = np.outer(w1d, w1d)
    prob_sum = np.zeros((ph, pw), dtype=np.float32)
    size_sum = np.zeros((ph, pw), dtype=np.float32)
    weight_sum = np.zeros((ph, pw), dtype=np.float32)

    use_cuda_amp = device.startswith("cuda")
    for k in range(0, total_patches, batch_size):
        batch = coords[k : k + batch_size]
        patches = np.stack([padded[i : i + crop, j : j + crop] for i, j in batch]).astype(np.float32)
        patches = (patches / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(patches.transpose(0, 3, 1, 2))).to(
            device, non_blocking=use_cuda_amp
        )
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            out = model(tensor).float()
        out[:, 0] = out[:, 0].sigmoid()

        preds = out.cpu().numpy()
        for (i, j), (prob_map, log_r_map) in zip(batch, preds):
            sl = np.s_[i : i + crop, j : j + crop]
            prob_sum[sl] += prob_map * win
            size_sum[sl] += log_r_map * win
            weight_sum[sl] += win

        if progress_cb:
            done_patches = min(total_patches, k + len(batch))
            progress_cb(
                {
                    "stage": "running_inference",
                    "message": f"Inference {done_patches}/{total_patches} patches",
                    "patches_done": done_patches,
                    "patches_total": total_patches,
                }
            )

    sl = np.s_[pad : pad + h, pad : pad + w]
    denom = np.maximum(weight_sum[sl], 1e-6)
    heat = prob_sum[sl] / denom
    radii = r0 * np.exp(np.clip(size_sum[sl] / denom, -2.0, 2.0))
    return heat, radii


def detect_crowns(
    heat: np.ndarray,
    radii: np.ndarray,
    threshold: float,
    valid: np.ndarray,
    gsd: float,
    min_dist_m: float,
) -> np.ndarray:
    """Detect tree centres using a Euclidean-disk maximum filter and collapse plateaus.

    Returns float array with columns [col, row, radius_m, score].
    """
    radius_px = max(1e-6, min_dist_m / gsd)
    n = int(math.ceil(radius_px))
    yy, xx = np.ogrid[-n : n + 1, -n : n + 1]
    footprint = (xx * xx + yy * yy) <= (radius_px * radius_px)

    masked = np.where(valid, heat, -1.0)
    peaks = (masked >= threshold) & (masked == maximum_filter(masked, footprint=footprint))
    groups, count = label(peaks, structure=np.ones((3, 3), dtype=int))
    if not count:
        return np.empty((0, 4), dtype=np.float64)

    positions = np.array(maximum_position(masked, groups, np.arange(1, count + 1))).reshape(-1, 2)
    rows, cols = positions[:, 0], positions[:, 1]
    return np.column_stack([cols, rows, radii[rows, cols], heat[rows, cols]]).astype(np.float64)


def vectorize_crowns_to_wgs84(
    pred: np.ndarray,
    tf: Affine,
    utm_crs: Any,
    geom_utm: BaseGeometry,
    circle_quad_segs: int = 12,
) -> list[dict[str, Any]]:
    """Filter centres inside geom_utm, buffer circles in UTM metres, and reproject to EPSG:4326."""
    if len(pred) == 0:
        return []

    xs = tf.c + (pred[:, 0] + 0.5) * tf.a
    ys = tf.f + (pred[:, 1] + 0.5) * tf.e
    prepared = prep(geom_utm)
    to_4326 = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

    detections: list[dict[str, Any]] = []
    for x, y, radius_m, score in zip(xs, ys, pred[:, 2], pred[:, 3]):
        pt_utm = Point(float(x), float(y))
        if not prepared.covers(pt_utm):
            continue
        r = float(radius_m)
        lon, lat = to_4326.transform(float(x), float(y))
        circle_utm = pt_utm.buffer(r, quad_segs=circle_quad_segs)
        circle_4326 = shapely_transform(to_4326.transform, circle_utm)
        detections.append(
            {
                "lon": float(lon),
                "lat": float(lat),
                "radius_m": round(r, 3),
                "diameter_m": round(2.0 * r, 3),
                "area_m2": round(math.pi * r * r, 3),
                "score": round(float(score), 5),
                "crown_geojson": mapping(circle_4326),
            }
        )
    return detections
