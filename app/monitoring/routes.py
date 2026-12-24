"""FastAPI router for multi-sensor field monitoring endpoints."""

from __future__ import annotations

from datetime import date
import json
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from shapely.geometry import Point, mapping
from shapely.geometry.base import BaseGeometry

from app.geojson_utils import (
    extract_features_from_geojson,
    extract_features_from_upload,
    extract_tree_points_by_plot,
    resolve_date_range,
)
from app.monitoring.service import MonitorService
from app.schemas import MonitorRequest, MonitorResponse
from app.sse import stream_worker_response

router = APIRouter(tags=["monitoring"])


def _parse_monitor_payload(
    payload: dict[str, Any],
    start_date: str | None,
    end_date: str | None,
    max_cloud_pct: int | None,
    default_days: int,
) -> tuple[list[tuple[BaseGeometry, dict[str, Any]]], dict[int, list[Point]], date, date, int]:
    if "geojson" in payload:
        try:
            req = MonitorRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        geojson_dict = req.geojson
        trees_dict = req.trees
        eff_start = start_date or req.start_date
        eff_end = end_date or req.end_date
        eff_cloud = max_cloud_pct if max_cloud_pct is not None else req.max_cloud_pct
    else:
        geojson_dict = payload
        trees_dict = None
        eff_start = start_date
        eff_end = end_date
        eff_cloud = max_cloud_pct if max_cloud_pct is not None else 60

    items_4326 = extract_features_from_geojson(geojson_dict)
    trees_by_plot = extract_tree_points_by_plot(trees_dict)
    s_dt, e_dt = resolve_date_range(eff_start, eff_end, default_days=default_days)
    return items_4326, trees_by_plot, s_dt, e_dt, eff_cloud


def _build_monitor_response(
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    plots: list[dict[str, Any]],
    start_date: date,
    end_date: date,
) -> MonitorResponse:
    poly_features = []
    for (geom, props), plot in zip(items_4326, plots):
        poly_features.append(
            {
                "type": "Feature",
                "properties": {**props, "poly_id": plot["poly_id"], "status": plot["status"]},
                "geometry": mapping(geom),
            }
        )
    return MonitorResponse(
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        plots=plots,
        polygons={"type": "FeatureCollection", "features": poly_features},
    )


@router.post("/monitor", response_model=MonitorResponse)
def monitor(
    request: Request,
    payload: dict[str, Any] = Body(...),
    start_date: str | None = Query(default=None, description="Start date YYYY-MM-DD (default: 6 months ago)."),
    end_date: str | None = Query(default=None, description="End date YYYY-MM-DD (default: today)."),
    max_cloud_pct: int | None = Query(default=None, ge=5, le=100, description="Max STAC scene cloud cover % (default: 60)."),
) -> MonitorResponse:
    service: MonitorService = request.app.state.monitor
    items_4326, trees_by_plot, s_dt, e_dt, eff_cloud = _parse_monitor_payload(
        payload, start_date, end_date, max_cloud_pct, service.settings.monitor_default_days
    )
    try:
        plots = service.monitor_plots(
            items_4326=items_4326,
            start_date=s_dt,
            end_date=e_dt,
            trees_by_plot=trees_by_plot,
            max_cloud_pct=eff_cloud,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _build_monitor_response(items_4326, plots, s_dt, e_dt)


@router.post("/monitor/stream")
async def monitor_stream(
    request: Request,
    payload: dict[str, Any] = Body(...),
    start_date: str | None = Query(default=None, description="Start date YYYY-MM-DD (default: 6 months ago)."),
    end_date: str | None = Query(default=None, description="End date YYYY-MM-DD (default: today)."),
    max_cloud_pct: int | None = Query(default=None, ge=5, le=100, description="Max STAC scene cloud cover % (default: 60)."),
) -> StreamingResponse:
    service: MonitorService = request.app.state.monitor
    items_4326, trees_by_plot, s_dt, e_dt, eff_cloud = _parse_monitor_payload(
        payload, start_date, end_date, max_cloud_pct, service.settings.monitor_default_days
    )

    def worker(emit):
        plots = service.monitor_plots(
            items_4326=items_4326,
            start_date=s_dt,
            end_date=e_dt,
            trees_by_plot=trees_by_plot,
            max_cloud_pct=eff_cloud,
            progress_cb=emit,
        )
        return _build_monitor_response(items_4326, plots, s_dt, e_dt).model_dump()

    return stream_worker_response(worker)


@router.post("/monitor/upload", response_model=MonitorResponse)
async def monitor_upload(
    request: Request,
    file: UploadFile = File(...),
    trees_json: str | None = Query(default=None, description="Optional GeoJSON string of tree points."),
    start_date: str | None = Query(default=None, description="Start date YYYY-MM-DD (default: 6 months ago)."),
    end_date: str | None = Query(default=None, description="End date YYYY-MM-DD (default: today)."),
    max_cloud_pct: int = Query(default=60, ge=5, le=100, description="Max STAC scene cloud cover %."),
) -> MonitorResponse:
    service: MonitorService = request.app.state.monitor
    items_4326 = extract_features_from_upload(await file.read(), filename=file.filename)
    trees_by_plot = extract_tree_points_by_plot(json.loads(trees_json) if trees_json else None)
    s_dt, e_dt = resolve_date_range(start_date, end_date, default_days=service.settings.monitor_default_days)
    plots = service.monitor_plots(
        items_4326=items_4326,
        start_date=s_dt,
        end_date=e_dt,
        trees_by_plot=trees_by_plot,
        max_cloud_pct=max_cloud_pct,
    )
    return _build_monitor_response(items_4326, plots, s_dt, e_dt)


@router.post("/monitor/upload/stream")
async def monitor_upload_stream(
    request: Request,
    file: UploadFile = File(...),
    start_date: str | None = Query(default=None, description="Start date YYYY-MM-DD (default: 6 months ago)."),
    end_date: str | None = Query(default=None, description="End date YYYY-MM-DD (default: today)."),
    max_cloud_pct: int = Query(default=60, ge=5, le=100, description="Max STAC scene cloud cover %."),
) -> StreamingResponse:
    service: MonitorService = request.app.state.monitor
    items_4326 = extract_features_from_upload(await file.read(), filename=file.filename)
    s_dt, e_dt = resolve_date_range(start_date, end_date, default_days=service.settings.monitor_default_days)

    def worker(emit):
        plots = service.monitor_plots(
            items_4326=items_4326,
            start_date=s_dt,
            end_date=e_dt,
            max_cloud_pct=max_cloud_pct,
            progress_cb=emit,
        )
        return _build_monitor_response(items_4326, plots, s_dt, e_dt).model_dump()

    return stream_worker_response(worker)
