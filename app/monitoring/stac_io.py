"""Planetary Computer STAC search, COG window reading, and spatial index PNG rendering."""

from __future__ import annotations

import base64
from datetime import date
import io
import math
import os
from typing import Any

# Configure GDAL/vsicurl defaults once at import time instead of mutating Env inside worker threads.
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff,.TIFF")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "15")
os.environ.setdefault("GDAL_HTTP_CONNECTTIMEOUT", "10")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "2")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "5000000")

import cv2
import matplotlib
import numpy as np
from PIL import Image
import planetary_computer
from pystac_client import Client
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, transform_bounds
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

_COLORMAP_CACHE: dict[str, np.ndarray] = {}


def get_colormap_lut(name: str = "RdYlGn") -> np.ndarray:
    """Return a cached 256x3 uint8 RGB lookup table for fast array colorization."""
    lut = _COLORMAP_CACHE.get(name)
    if lut is None:
        cmap = matplotlib.colormaps[name]
        lut = (cmap(np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint8)
        _COLORMAP_CACHE[name] = lut
    return lut


def open_stac_catalog(stac_url: str) -> Client:
    """Open the Planetary Computer STAC API with automatic SAS asset signing."""
    return Client.open(stac_url, modifier=planetary_computer.sign_inplace)


def subsample_items(items: list[Any], max_items: int) -> list[Any]:
    """Chronologically sort STAC items and evenly subsample when above max_items."""
    ordered = sorted(items, key=lambda it: it.datetime.isoformat() if it.datetime else it.id)
    if len(ordered) <= max_items or max_items <= 0:
        return ordered
    if max_items == 1:
        return [ordered[-1]]
    indices = sorted({int(round(i * (len(ordered) - 1) / (max_items - 1))) for i in range(max_items)})
    return [ordered[idx] for idx in indices]


def search_stac_items(
    catalog: Client,
    collection: str,
    bbox_4326: tuple[float, float, float, float],
    start_date: date,
    end_date: date,
    max_items: int,
    query: dict[str, Any] | None = None,
) -> list[Any]:
    """Search a STAC collection over bbox and date range, returning sorted/capped items."""
    search_kwargs: dict[str, Any] = {
        "collections": [collection],
        "bbox": list(bbox_4326),
        "datetime": f"{start_date.isoformat()}T00:00:00Z/{end_date.isoformat()}T23:59:59Z",
    }
    if query:
        search_kwargs["query"] = query

    search = catalog.search(**search_kwargs)
    items = list(search.items())
    return subsample_items(items, max_items)


def compute_plot_grid(
    geom_3857: BaseGeometry,
    centre_lat: float,
    tree_points_3857: list[Point] | None = None,
    gsd_m: float = 10.0,
    pad_m: float = 15.0,
) -> tuple[Affine, int, int, np.ndarray, np.ndarray | None]:
    """Build an EPSG:3857 raster grid and boolean plot (+ optional tree-crown) masks."""
    cos_lat = max(0.1, math.cos(math.radians(centre_lat)))
    res_3857 = gsd_m / cos_lat
    minx, miny, maxx, maxy = geom_3857.buffer(pad_m / cos_lat).bounds

    width = max(4, min(1024, int(math.ceil((maxx - minx) / res_3857))))
    height = max(4, min(1024, int(math.ceil((maxy - miny) / res_3857))))
    # Recompute resolution if clamped to 1024 px so the full polygon fits
    res_x = (maxx - minx) / width
    res_y = (maxy - miny) / height
    res = max(res_x, res_y)
    tf = from_origin(minx, maxy, res, res)

    plot_mask = rasterize(
        [(geom_3857, 1)],
        out_shape=(height, width),
        transform=tf,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)

    tree_mask: np.ndarray | None = None
    if tree_points_3857:
        crown_buf = 5.0 / cos_lat
        crowns = [(pt.buffer(crown_buf), 1) for pt in tree_points_3857]
        raw_trees = rasterize(
            crowns,
            out_shape=(height, width),
            transform=tf,
            dtype="uint8",
            all_touched=True,
        ).astype(bool)
        masked_trees = raw_trees & plot_mask
        if np.any(masked_trees):
            tree_mask = masked_trees

    return tf, width, height, plot_mask, tree_mask


def read_stac_assets(
    item: Any,
    asset_resamplings: dict[str, Resampling],
    target_tf: Affine,
    width: int,
    height: int,
) -> dict[str, np.ndarray]:
    """Read signed COG asset windows aligned onto the target EPSG:3857 grid."""
    arrays: dict[str, np.ndarray] = {}
    for key, resampling in asset_resamplings.items():
        asset = item.assets.get(key)
        if asset is None:
            continue
        with rasterio.open(asset.href) as src:
            nodata = src.nodata
            with WarpedVRT(
                src,
                crs="EPSG:3857",
                transform=target_tf,
                width=width,
                height=height,
                resampling=resampling,
            ) as vrt:
                data = vrt.read(1).astype(np.float32)
                if nodata is not None and not np.isnan(nodata):
                    data = np.where(data == nodata, np.nan, data)
                arrays[key] = data
    return arrays


def render_index_png(
    values: np.ndarray,
    plot_mask: np.ndarray,
    target_tf: Affine,
    vmin: float = 0.0,
    vmax: float = 0.85,
    cmap_name: str = "RdYlGn",
    max_dim: int = 512,
) -> tuple[str, list[float], int, int]:
    """Encode a 2D index array as a transparent PNG overlay with WGS84 bounds."""
    h, w = values.shape
    valid = plot_mask & np.isfinite(values)

    norm = np.clip((np.nan_to_num(values, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        out_w = max(1, int(round(w * scale)))
        out_h = max(1, int(round(h * scale)))
        norm = cv2.resize(norm.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        out_w, out_h = w, h

    lut = get_colormap_lut(cmap_name)
    idx = np.clip((norm * 255.0).round().astype(np.int32), 0, 255)
    rgb = lut[idx]
    alpha = np.where(valid, 210, 0).astype(np.uint8)

    rgba = np.dstack([rgb, alpha])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    west_3857, north_3857 = target_tf * (0, 0)
    east_3857, south_3857 = target_tf * (w, h)
    west, south, east, north = transform_bounds(
        "EPSG:3857", "EPSG:4326", west_3857, south_3857, east_3857, north_3857
    )
    return encoded, [float(west), float(south), float(east), float(north)], out_w, out_h
