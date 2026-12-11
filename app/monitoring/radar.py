"""Sentinel-1 RTC radar vegetation index (RVI) and backscatter processing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable

import numpy as np
from rasterio.transform import Affine
from rasterio.warp import Resampling

from app.monitoring.stac_io import read_stac_assets

logger = logging.getLogger(__name__)


def compute_s1_metrics_from_arrays(
    arrays: dict[str, np.ndarray],
    plot_mask: np.ndarray,
    tree_mask: np.ndarray | None = None,
) -> dict[str, float | None] | None:
    """Compute Radar Vegetation Index (RVI) and VH/VV dB from linear Sentinel-1 RTC."""
    if "vv" not in arrays or "vh" not in arrays:
        return None

    vv = arrays["vv"]
    vh = arrays["vh"]
    valid = plot_mask & np.isfinite(vv) & np.isfinite(vh) & (vv > 0.0) & (vh > 0.0)
    if not np.any(valid):
        return None

    rvi_map = np.full_like(vv, np.nan, dtype=np.float32)
    rvi_map[valid] = np.clip((4.0 * vh[valid]) / (vv[valid] + vh[valid]), 0.0, 1.5)
    vh_db_map = np.full_like(vh, np.nan, dtype=np.float32)
    vh_db_map[valid] = 10.0 * np.log10(np.clip(vh[valid], 1e-6, None))
    vv_db_map = np.full_like(vv, np.nan, dtype=np.float32)
    vv_db_map[valid] = 10.0 * np.log10(np.clip(vv[valid], 1e-6, None))

    tree_rvi = None
    if tree_mask is not None:
        tv = valid & tree_mask
        if np.any(tv):
            tree_rvi = round(float(np.mean(rvi_map[tv])), 4)

    return {
        "rvi": round(float(np.mean(rvi_map[valid])), 4),
        "vh_db": round(float(np.mean(vh_db_map[valid])), 3),
        "vv_db": round(float(np.mean(vv_db_map[valid])), 3),
        "tree_rvi": tree_rvi,
    }


def fetch_sentinel1_series(
    items: list[Any],
    target_tf: Affine,
    width: int,
    height: int,
    plot_mask: np.ndarray,
    tree_mask: np.ndarray | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Read Sentinel-1 RTC COG windows in parallel and return chronological radar series."""
    asset_resamplings = {"vv": Resampling.bilinear, "vh": Resampling.bilinear}
    total = len(items)
    if total == 0:
        return []

    def process_one(item: Any):
        dt = item.datetime.date().isoformat() if item.datetime else item.id
        try:
            arrays = read_stac_assets(item, asset_resamplings, target_tf, width, height)
            res = compute_s1_metrics_from_arrays(arrays, plot_mask, tree_mask)
            return dt, res
        except Exception as exc:
            logger.warning("Skipping Sentinel-1 item %s due to read error: %s", item.id, exc)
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
