"""Orchestrates multi-sensor field monitoring (Sentinel-2, Sentinel-1, Landsat, CHIRPS/Open-Meteo)."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Callable

import requests
from shapely.geometry import Point, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from app.config import Settings
from app.inference import _TO_3857
from app.monitoring.alerts import evaluate_plot_alerts
from app.monitoring.climate import fetch_rainfall_with_fallback
from app.monitoring.optical import fetch_landsat_series, fetch_sentinel2_series
from app.monitoring.radar import fetch_sentinel1_series
from app.monitoring.stac_io import compute_plot_grid, open_stac_catalog, search_stac_items


def _latest_value(series: list[dict[str, Any]], key: str) -> float | None:
    for row in reversed(series):
        if row.get(key) is not None:
            return float(row[key])
    return None


class MonitorService:
    """Fetches and fuses Planetary Computer STAC imagery and CHIRPS/Open-Meteo rainfall."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = requests.Session()

    def close(self) -> None:
        self.session.close()

    def monitor_plots(
        self,
        items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
        start_date: date,
        end_date: date,
        trees_by_plot: dict[int, list[Point]] | None = None,
        max_cloud_pct: int = 60,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run multi-sensor monitoring across all input polygons."""
        total_plots = len(items_4326)
        trees_map = trees_by_plot or {}

        def emit(evt: dict[str, Any]) -> None:
            if progress_cb:
                progress_cb(evt)

        emit(
            {
                "stage": "starting",
                "message": f"Connecting to Planetary Computer STAC for {total_plots} plot(s)...",
                "plot_index": 0,
                "plot_total": total_plots,
            }
        )
        catalog = open_stac_catalog(self.settings.pc_stac_url)

        results: list[dict[str, Any]] = []
        for idx, (geom_4326, props) in enumerate(items_4326):
            plot_no = idx + 1
            geom_3857 = shapely_transform(_TO_3857.transform, geom_4326)
            centre = geom_4326.centroid
            lat, lon = float(centre.y), float(centre.x)
            cos_lat = max(0.1, math.cos(math.radians(lat)))
            area_ha = round((geom_3857.area * (cos_lat**2)) / 10000.0, 2)

            pts_4326 = trees_map.get(idx, [])
            pts_3857 = [shapely_transform(_TO_3857.transform, pt) for pt in pts_4326]
            tf, width, height, plot_mask, tree_mask = compute_plot_grid(
                geom_3857=geom_3857,
                centre_lat=lat,
                tree_points_3857=pts_3857,
            )

            emit(
                {
                    "stage": "searching_stac",
                    "message": f"Plot {plot_no}/{total_plots}: Searching Sentinel-2, Sentinel-1 & Landsat scenes...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                }
            )
            bbox = geom_4326.bounds
            s2_items = search_stac_items(
                catalog,
                "sentinel-2-l2a",
                bbox,
                start_date,
                end_date,
                max_items=self.settings.monitor_max_s2_scenes,
                query={"eo:cloud_cover": {"lt": max_cloud_pct}},
            )
            s1_items = search_stac_items(
                catalog,
                "sentinel-1-rtc",
                bbox,
                start_date,
                end_date,
                max_items=self.settings.monitor_max_s1_scenes,
            )
            ls_items = search_stac_items(
                catalog,
                "landsat-c2-l2",
                bbox,
                start_date,
                end_date,
                max_items=self.settings.monitor_max_landsat_scenes,
                query={"eo:cloud_cover": {"lt": max_cloud_pct}},
            )

            emit(
                {
                    "stage": "sentinel2",
                    "message": f"Plot {plot_no}/{total_plots}: Reading {len(s2_items)} Sentinel-2 L2A scenes...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                    "done": 0,
                    "total": len(s2_items),
                }
            )
            s2_series, overlays = fetch_sentinel2_series(
                s2_items,
                tf,
                width,
                height,
                plot_mask,
                tree_mask=tree_mask,
                overlay_max_dim=self.settings.monitor_overlay_max_dim,
                progress_cb=lambda d, t, pn=plot_no: emit(
                    {
                        "stage": "sentinel2",
                        "message": f"Plot {pn}/{total_plots}: Processed {d}/{t} Sentinel-2 scenes",
                        "plot_index": pn,
                        "plot_total": total_plots,
                        "done": d,
                        "total": t,
                    }
                ),
            )

            emit(
                {
                    "stage": "sentinel1",
                    "message": f"Plot {plot_no}/{total_plots}: Reading {len(s1_items)} Sentinel-1 RTC radar scenes...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                    "done": 0,
                    "total": len(s1_items),
                }
            )
            s1_series = fetch_sentinel1_series(
                s1_items,
                tf,
                width,
                height,
                plot_mask,
                tree_mask=tree_mask,
                progress_cb=lambda d, t, pn=plot_no: emit(
                    {
                        "stage": "sentinel1",
                        "message": f"Plot {pn}/{total_plots}: Processed {d}/{t} Sentinel-1 scenes",
                        "plot_index": pn,
                        "plot_total": total_plots,
                        "done": d,
                        "total": t,
                    }
                ),
            )

            emit(
                {
                    "stage": "landsat",
                    "message": f"Plot {plot_no}/{total_plots}: Reading {len(ls_items)} Landsat C2 L2 thermal scenes...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                    "done": 0,
                    "total": len(ls_items),
                }
            )
            landsat_series = fetch_landsat_series(
                ls_items,
                tf,
                width,
                height,
                plot_mask,
                progress_cb=lambda d, t, pn=plot_no: emit(
                    {
                        "stage": "landsat",
                        "message": f"Plot {pn}/{total_plots}: Processed {d}/{t} Landsat scenes",
                        "plot_index": pn,
                        "plot_total": total_plots,
                        "done": d,
                        "total": t,
                    }
                ),
            )

            emit(
                {
                    "stage": "rainfall",
                    "message": f"Plot {plot_no}/{total_plots}: Fetching CHIRPS rainfall (Open-Meteo fallback)...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                }
            )
            rainfall = fetch_rainfall_with_fallback(
                session=self.session,
                climateserv_url=self.settings.climateserv_url,
                open_meteo_url=self.settings.open_meteo_url,
                geom_4326_dict=mapping(geom_4326),
                lat=lat,
                lon=lon,
                start_date=start_date,
                end_date=end_date,
            )

            emit(
                {
                    "stage": "analyzing",
                    "message": f"Plot {plot_no}/{total_plots}: Evaluating canopy health & stress alerts...",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                }
            )
            status, alerts = evaluate_plot_alerts(s2_series, s1_series, landsat_series, rainfall)

            tree_count = len(pts_4326) if pts_4326 else props.get("tree_count")
            summary = {
                "area_ha": area_ha,
                "tree_count": int(tree_count) if tree_count is not None else None,
                "tree_masked": tree_mask is not None,
                "latest_ndvi": _latest_value(s2_series, "ndvi"),
                "latest_ndre": _latest_value(s2_series, "ndre"),
                "latest_ndmi": _latest_value(s2_series, "ndmi"),
                "latest_tree_ndvi": _latest_value(s2_series, "tree_ndvi"),
                "latest_rvi": _latest_value(s1_series, "rvi"),
                "latest_vh_db": _latest_value(s1_series, "vh_db"),
                "latest_lst_c": _latest_value(landsat_series, "lst_c"),
                "total_rainfall_mm": rainfall["total_rainfall_mm"],
                "last_30d_rainfall_mm": rainfall["last_30d_rainfall_mm"],
                "dry_days_streak": rainfall["dry_days_streak"],
                "rainfall_source": rainfall["source"],
                "s2_scenes": len(s2_series),
                "s1_scenes": len(s1_series),
                "landsat_scenes": len(landsat_series),
            }

            emit(
                {
                    "stage": "plot_done",
                    "message": f"Plot {plot_no}/{total_plots}: Status {status.upper()} ({len(s2_series)} S2, {len(s1_series)} S1, {len(landsat_series)} Landsat).",
                    "plot_index": plot_no,
                    "plot_total": total_plots,
                    "poly_id": idx,
                    "status": status,
                }
            )

            results.append(
                {
                    "poly_id": idx,
                    "properties": props,
                    "status": status,
                    "summary": summary,
                    "alerts": alerts,
                    "sentinel2": s2_series,
                    "sentinel1": s1_series,
                    "landsat": landsat_series,
                    "rainfall": rainfall,
                    "overlays": overlays,
                }
            )

        return results
