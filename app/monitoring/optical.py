"""Sentinel-2 L2A and Landsat C2 L2 optical/thermal processing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable

import numpy as np
from rasterio.transform import Affine
from rasterio.warp import Resampling

from app.monitoring.stac_io import read_stac_assets, render_index_png

logger = logging.getLogger(__name__)

# Sentinel-2 SCL classes considered clear: 4=Vegetation, 5=Not-vegetated, 6=Water, 7=Unclassified
_S2_CLEAR_CLASSES = np.array([4, 5, 6, 7], dtype=np.int32)
_LANDSAT_CLOUD_MASK = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    out = np.full_like(a, np.nan, dtype=np.float32)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(denom) > 1e-5)
    out[valid] = (a[valid] - b[valid]) / denom[valid]
    return np.clip(out, -1.0, 1.0)


def _masked_mean(arr: np.ndarray, mask: np.ndarray | None) -> float | None:
    if mask is None:
        return None
    vals = arr[mask & np.isfinite(arr)]
    return round(float(np.mean(vals)), 4) if vals.size > 0 else None


def _s2_reflectance(raw: np.ndarray, has_boa_offset: bool) -> np.ndarray:
    valid = np.isfinite(raw) & (raw > 0)
    out = np.full_like(raw, np.nan, dtype=np.float32)
    vals = raw[valid]
    if has_boa_offset:
        vals = np.maximum(0.0, vals - 1000.0)
    out[valid] = vals / 10000.0
    return out


def compute_s2_indices_from_arrays(
    arrays: dict[str, np.ndarray],
    plot_mask: np.ndarray,
    tree_mask: np.ndarray | None = None,
    has_boa_offset: bool = True,
    min_clear_frac: float = 0.2,
) -> dict[str, Any] | None:
    """Compute cloud-masked NDVI, NDRE, NDMI metrics and 2D maps from Sentinel-2 bands."""
    req = ("B04", "B05", "B08", "B11", "SCL")
    if any(k not in arrays for k in req):
        return None

    scl = np.round(arrays["SCL"]).astype(np.int32)
    clear_mask = plot_mask & np.isin(scl, _S2_CLEAR_CLASSES)
    total_plot_px = int(np.count_nonzero(plot_mask))
    clear_px = int(np.count_nonzero(clear_mask))
    if total_plot_px == 0 or (clear_px / total_plot_px) < min_clear_frac:
        return None

    b04 = _s2_reflectance(arrays["B04"], has_boa_offset)
    b05 = _s2_reflectance(arrays["B05"], has_boa_offset)
    b08 = _s2_reflectance(arrays["B08"], has_boa_offset)
    b11 = _s2_reflectance(arrays["B11"], has_boa_offset)

    ndvi_map = np.where(clear_mask, _safe_ratio(b08, b04), np.nan)
    ndre_map = np.where(clear_mask, _safe_ratio(b08, b05), np.nan)
    ndmi_map = np.where(clear_mask, _safe_ratio(b08, b11), np.nan)

    valid_tree = (clear_mask & tree_mask) if tree_mask is not None else None
    return {
        "clear_fraction": round(clear_px / total_plot_px, 3),
        "ndvi": _masked_mean(ndvi_map, clear_mask),
        "ndre": _masked_mean(ndre_map, clear_mask),
        "ndmi": _masked_mean(ndmi_map, clear_mask),
        "tree_ndvi": _masked_mean(ndvi_map, valid_tree),
        "tree_ndre": _masked_mean(ndre_map, valid_tree),
        "tree_ndmi": _masked_mean(ndmi_map, valid_tree),
        "ndvi_map": ndvi_map,
        "ndre_map": ndre_map,
        "ndmi_map": ndmi_map,
    }


def compute_landsat_from_arrays(
    arrays: dict[str, np.ndarray],
    plot_mask: np.ndarray,
    min_clear_frac: float = 0.2,
) -> dict[str, Any] | None:
    """Compute cloud-masked Landsat C2 L2 NDVI and Land Surface Temperature (deg C)."""
    if "qa_pixel" not in arrays:
        return None

    qa_raw = arrays["qa_pixel"]
    qa_valid = np.isfinite(qa_raw)
    qa = np.where(qa_valid, np.round(qa_raw), 1).astype(np.int32)
    clear_mask = plot_mask & qa_valid & ((qa & _LANDSAT_CLOUD_MASK) == 0)

    total_px = int(np.count_nonzero(plot_mask))
    clear_px = int(np.count_nonzero(clear_mask))
    if total_px == 0 or (clear_px / total_px) < min_clear_frac:
        return None

    ndvi_val = None
    if "red" in arrays and "nir08" in arrays:
        red = np.where(arrays["red"] > 0, arrays["red"] * 0.0000275 - 0.2, np.nan)
        nir = np.where(arrays["nir08"] > 0, arrays["nir08"] * 0.0000275 - 0.2, np.nan)
        ndvi_val = _masked_mean(_safe_ratio(nir, red), clear_mask)

    lst_c = None
    if "lwir11" in arrays:
        dn = arrays["lwir11"]
        lst = np.where(dn > 0, dn * 0.00341802 + 149.0 - 273.15, np.nan)
        lst = np.where((lst >= -40.0) & (lst <= 75.0), lst, np.nan)
        lst_c = _masked_mean(lst, clear_mask)

    if ndvi_val is None and lst_c is None:
        return None
    return {"landsat_ndvi": ndvi_val, "lst_c": lst_c}


def _s2_has_boa_offset(item: Any) -> bool:
    baseline = item.properties.get("s2:processing_baseline")
    try:
        return float(baseline) >= 4.0 if baseline is not None else True
    except (TypeError, ValueError):
        return True


def fetch_sentinel2_series(
    items: list[Any],
    target_tf: Affine,
    width: int,
    height: int,
    plot_mask: np.ndarray,
    tree_mask: np.ndarray | None = None,
    overlay_max_dim: int = 512,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read Sentinel-2 COG windows in parallel and return chronological series + latest overlays."""
    asset_resamplings = {
        "B04": Resampling.bilinear,
        "B05": Resampling.bilinear,
        "B08": Resampling.bilinear,
        "B11": Resampling.bilinear,
        "SCL": Resampling.nearest,
    }
    total = len(items)
    if total == 0:
        return [], {}

    def process_one(item: Any):
        dt = item.datetime.date().isoformat() if item.datetime else item.id
        try:
            # Read SCL cloud mask first so cloudy scenes skip the 4 spectral bands
            arrays = read_stac_assets(item, {"SCL": Resampling.nearest}, target_tf, width, height)
            if "SCL" not in arrays:
                return dt, None
            scl = np.round(arrays["SCL"]).astype(np.int32)
            clear_px = int(np.count_nonzero(plot_mask & np.isin(scl, _S2_CLEAR_CLASSES)))
            total_px = int(np.count_nonzero(plot_mask))
            if total_px == 0 or (clear_px / total_px) < 0.2:
                return dt, None

            missing_bands = {k: v for k, v in asset_resamplings.items() if k != "SCL" and k not in arrays}
            if missing_bands:
                arrays.update(read_stac_assets(item, missing_bands, target_tf, width, height))

            res = compute_s2_indices_from_arrays(
                arrays, plot_mask, tree_mask, has_boa_offset=_s2_has_boa_offset(item)
            )
            return dt, res
        except Exception as exc:
            logger.warning("Skipping Sentinel-2 item %s due to read error: %s", item.id, exc)
            return dt, None

    records: list[tuple[str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=min(4, total)) as ex:
        futures = [ex.submit(process_one, it) for it in items]
        for done_i, fut in enumerate(as_completed(futures), start=1):
            dt, res = fut.result()
            if progress_cb:
                progress_cb(done_i, total)
            if res is not None:
                records.append((dt, res))

    records.sort(key=lambda r: r[0])
    # Deduplicate same-date overlapping granules by keeping the clearest observation
    by_date: dict[str, dict[str, Any]] = {}
    for dt, res in records:
        prev = by_date.get(dt)
        if prev is None or res["clear_fraction"] > prev["clear_fraction"]:
            by_date[dt] = res

    series: list[dict[str, Any]] = []
    latest_maps: dict[str, Any] | None = None
    latest_date: str | None = None
    for dt in sorted(by_date.keys()):
        res = by_date[dt]
        series.append(
            {
                "date": dt,
                "ndvi": res["ndvi"],
                "ndre": res["ndre"],
                "ndmi": res["ndmi"],
                "tree_ndvi": res["tree_ndvi"],
                "tree_ndre": res["tree_ndre"],
                "tree_ndmi": res["tree_ndmi"],
                "clear_fraction": res["clear_fraction"],
            }
        )
        latest_maps = res
        latest_date = dt

    overlays: dict[str, dict[str, Any]] = {}
    if latest_maps is not None and latest_date is not None:
        specs = [
            ("ndvi", "ndvi_map", -0.1, 0.85, "RdYlGn"),
            ("ndre", "ndre_map", -0.1, 0.65, "RdYlGn"),
            ("ndmi", "ndmi_map", -0.4, 0.60, "RdYlBu"),
        ]
        for key, map_key, vmin, vmax, cmap in specs:
            b64, bounds_4326, out_w, out_h = render_index_png(
                latest_maps[map_key],
                plot_mask,
                target_tf,
                vmin=vmin,
                vmax=vmax,
                cmap_name=cmap,
                max_dim=overlay_max_dim,
            )
            overlays[key] = {
                "index_name": key,
                "date": latest_date,
                "content_type": "image/png",
                "image_base64": b64,
                "bounds_4326": bounds_4326,
                "width": out_w,
                "height": out_h,
                "vmin": vmin,
                "vmax": vmax,
            }

    return series, overlays


def fetch_landsat_series(
    items: list[Any],
    target_tf: Affine,
    width: int,
    height: int,
    plot_mask: np.ndarray,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Read Landsat C2 L2 thermal/optical windows in parallel and return chronological series."""
    asset_resamplings = {
        "red": Resampling.bilinear,
        "nir08": Resampling.bilinear,
        "lwir11": Resampling.bilinear,
        "qa_pixel": Resampling.nearest,
    }
    total = len(items)
    if total == 0:
        return []

    def process_one(item: Any):
        dt = item.datetime.date().isoformat() if item.datetime else item.id
        try:
            # Read qa_pixel first so cloudy Landsat scenes skip red/nir08/lwir11
            arrays = read_stac_assets(item, {"qa_pixel": Resampling.nearest}, target_tf, width, height)
            if "qa_pixel" not in arrays:
                return dt, None
            qa_raw = arrays["qa_pixel"]
            qa_valid = np.isfinite(qa_raw)
            qa = np.where(qa_valid, np.round(qa_raw), 1).astype(np.int32)
            clear_px = int(np.count_nonzero(plot_mask & qa_valid & ((qa & _LANDSAT_CLOUD_MASK) == 0)))
            total_px = int(np.count_nonzero(plot_mask))
            if total_px == 0 or (clear_px / total_px) < 0.2:
                return dt, None

            missing_bands = {k: v for k, v in asset_resamplings.items() if k != "qa_pixel" and k not in arrays}
            if missing_bands:
                arrays.update(read_stac_assets(item, missing_bands, target_tf, width, height))

            res = compute_landsat_from_arrays(arrays, plot_mask)
            return dt, res
        except Exception as exc:
            logger.warning("Skipping Landsat item %s due to read error: %s", item.id, exc)
            return dt, None

    by_date: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(4, total)) as ex:
        futures = [ex.submit(process_one, it) for it in items]
        for done_i, fut in enumerate(as_completed(futures), start=1):
            dt, res = fut.result()
            if progress_cb:
                progress_cb(done_i, total)
            if res is not None:
                by_date[dt] = res

    return [{"date": dt, **by_date[dt]} for dt in sorted(by_date.keys())]
