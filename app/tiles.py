"""Esri tile caching, resilient fetching, UTM grid reprojection, and heatmap PNG rendering."""

from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import io
import math
import threading
import time
from typing import Any, Callable

import cv2
import matplotlib
import numpy as np
from PIL import Image
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
import requests
from shapely.geometry.base import BaseGeometry

ORIGIN = 20037508.342789244

_MAGMA_CMAP = matplotlib.colormaps["magma"]
_MAGMA_RGB_LUT = (_MAGMA_CMAP(np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint8)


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
                    if arr.shape != (256, 256, 3):
                        raise ValueError(f"Unexpected tile shape: {arr.shape}")
                    tile_cache.put(cache_key, arr)
                    return xy, arr
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code == 404:
                    break
            except (requests.RequestException, OSError, ValueError) as exc:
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


def fetch_utm_rgb_grid(
    bounds_utm: tuple[float, float, float, float],
    utm_crs: Any,
    gsd: float,
    zoom: int,
    tile_url: str,
    session: requests.Session,
    tile_cache: TileCache,
    max_tiles: int = 1500,
    max_pixels: int = 12_000_000,
    timeout_s: float = 30.0,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, Affine, np.ndarray]:
    """Fetch Esri tiles and bilinearly reproject onto a metric local UTM grid at fixed GSD."""
    left, bottom, right, top = bounds_utm
    width = math.ceil((right - left) / gsd)
    height = math.ceil((top - bottom) / gsd)
    if min(width, height) < 1 or width * height > max_pixels:
        raise ValueError(
            f"Requested grid is {width} x {height} pixels (limit={max_pixels}). "
            "Split larger fields into smaller polygons or increase gsd."
        )

    dst_tf = from_origin(left, top, gsd, gsd)
    bounds_3857 = transform_bounds(utm_crs, "EPSG:3857", left, top - height * gsd, left + width * gsd, top)
    src_img, src_tf, _ = fetch_esri_bounds(
        bounds_3857=bounds_3857,
        zoom=zoom,
        tile_url=tile_url,
        session=session,
        tile_cache=tile_cache,
        max_tiles=max_tiles,
        timeout_s=timeout_s,
        progress_cb=progress_cb,
    )

    dest = np.zeros((3, height, width), dtype=np.uint8)
    reproject(
        src_img.transpose(2, 0, 1),
        dest,
        src_transform=src_tf,
        src_crs="EPSG:3857",
        dst_transform=dst_tf,
        dst_crs=utm_crs,
        resampling=Resampling.bilinear,
    )
    img = np.ascontiguousarray(dest.transpose(1, 2, 0))
    valid_mask = img.any(axis=2)
    img[~valid_mask] = 0
    return img, dst_tf, valid_mask


def render_heatmap_png(
    heatmap: np.ndarray,
    tf: Affine,
    geom: BaseGeometry,
    src_crs: Any = "EPSG:3857",
    max_dim: int = 1024,
    alpha_floor: float = 0.05,
) -> tuple[str, list[float], int, int]:
    """Crop a probability heatmap to polygon bounds and encode as a transparent magma PNG."""
    h, w = heatmap.shape
    raw_win = from_bounds(*geom.bounds, transform=tf)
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
        [(geom, 1)],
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
        mask = cv2.resize(mask.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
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

    west_src, north_src = crop_tf * (0, 0)
    east_src, south_src = crop_tf * (crop_w, crop_h)
    west, south, east, north = transform_bounds(src_crs, "EPSG:4326", west_src, south_src, east_src, north_src)
    return encoded, [float(west), float(south), float(east), float(north)], out_w, out_h
