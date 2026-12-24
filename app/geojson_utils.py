"""Shared GeoJSON parsing and date validation helpers."""

from __future__ import annotations

from datetime import date, timedelta
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from fastapi import HTTPException
import geopandas as gpd
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry

from app.inference import _to_builtin


def extract_features_from_geojson(payload: dict[str, Any]) -> list[tuple[BaseGeometry, dict[str, Any]]]:
    """Parse GeoJSON FeatureCollection, Feature, or Geometry into (shapely_geom_4326, properties) pairs."""
    gtype = payload.get("type")
    raw_items: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

    if gtype == "FeatureCollection":
        for feat in payload.get("features") or []:
            if isinstance(feat, dict):
                raw_items.append((feat.get("geometry"), dict(feat.get("properties") or {})))
    elif gtype == "Feature":
        raw_items.append((payload.get("geometry"), dict(payload.get("properties") or {})))
    elif gtype in ("Polygon", "MultiPolygon"):
        raw_items.append((payload, {}))
    else:
        raise HTTPException(
            status_code=422,
            detail="Unsupported GeoJSON type. Expected FeatureCollection, Feature, Polygon, or MultiPolygon.",
        )

    parsed: list[tuple[BaseGeometry, dict[str, Any]]] = []
    for geom_dict, props in raw_items:
        if not geom_dict:
            continue
        try:
            geom = shape(geom_dict)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid GeoJSON geometry: {exc}") from exc
        if geom.is_empty or not geom.is_valid:
            geom = geom.buffer(0) if not geom.is_empty else geom
        if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        parsed.append((geom, props))

    if not parsed:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found.")
    return parsed


def extract_features_from_upload(
    raw_bytes: bytes,
    filename: str | None = None,
    layer: str | None = None,
) -> list[tuple[BaseGeometry, dict[str, Any]]]:
    """Read an uploaded GeoJSON or GeoPackage file, normalizing any declared CRS to EPSG:4326."""
    suffix = Path(filename).suffix.lower() if filename else ""
    read_kwargs: dict[str, Any] = {"layer": layer} if layer else {}

    if suffix == ".gpkg":
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            gdf = gpd.read_file(tmp_path, **read_kwargs)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not parse uploaded GeoPackage: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        try:
            gdf = gpd.read_file(io.BytesIO(raw_bytes), **read_kwargs)
        except Exception:
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Could not parse uploaded vector file: {exc}") from exc
            return extract_features_from_geojson(payload)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
    if len(gdf) == 0:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found in uploaded file.")

    prop_cols = [c for c in gdf.columns if c != gdf.geometry.name]
    parsed: list[tuple[BaseGeometry, dict[str, Any]]] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        props = {col: (None if row[col] != row[col] else _to_builtin(row[col])) for col in prop_cols}
        parsed.append((geom, props))

    if not parsed:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found in uploaded file.")
    return parsed


def extract_tree_points_by_plot(trees_geojson: dict[str, Any] | None) -> dict[int, list[Point]]:
    """Group optional tree point GeoJSON features by poly_id (or assign to plot 0)."""
    if not trees_geojson:
        return {}
    features = trees_geojson.get("features") if trees_geojson.get("type") == "FeatureCollection" else []
    grouped: dict[int, list[Point]] = {}
    for feat in features or []:
        if not isinstance(feat, dict):
            continue
        geom_dict = feat.get("geometry")
        if not geom_dict or geom_dict.get("type") != "Point":
            continue
        coords = geom_dict.get("coordinates") or []
        if len(coords) < 2:
            continue
        props = feat.get("properties") or {}
        poly_id = int(props.get("poly_id", 0))
        grouped.setdefault(poly_id, []).append(Point(float(coords[0]), float(coords[1])))
    return grouped


def resolve_date_range(
    start_date: str | None,
    end_date: str | None,
    default_days: int = 180,
) -> tuple[date, date]:
    """Resolve and validate ISO YYYY-MM-DD start/end dates (defaults to last default_days)."""
    try:
        end = date.fromisoformat(end_date) if end_date else date.today()
        start = date.fromisoformat(start_date) if start_date else (end - timedelta(days=default_days))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid date format (expected YYYY-MM-DD): {exc}") from exc

    if start > end:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date.")
    if (end - start).days > 730:
        raise HTTPException(status_code=422, detail="Date range cannot exceed 730 days.")
    return start, end
