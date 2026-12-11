"""CHIRPS rainfall client (ClimateSERV) with Open-Meteo archive fallback."""

from __future__ import annotations

from datetime import date, datetime
import json
import time
from typing import Any

import requests


def _parse_chirps_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("data") or []
    out: list[dict[str, Any]] = []
    for row in rows:
        raw_date = row.get("isodate") or row.get("date")
        if not raw_date:
            continue
        try:
            iso = datetime.strptime(raw_date, "%m/%d/%Y").date().isoformat()
        except ValueError:
            iso = str(raw_date)[:10]

        val = row.get("value", {})
        avg = val.get("avg") if isinstance(val, dict) else row.get("raw_value")
        rain = max(0.0, float(avg)) if avg is not None else 0.0
        out.append({"date": iso, "rainfall_mm": round(rain, 2)})
    out.sort(key=lambda r: r["date"])
    return out


def fetch_chirps_climateserv(
    session: requests.Session,
    base_url: str,
    geom_4326_dict: dict[str, Any],
    start_date: date,
    end_date: date,
    timeout_s: float = 25.0,
) -> list[dict[str, Any]]:
    """Fetch daily CHIRPS rainfall from SERVIR ClimateSERV API."""
    submit_url = f"{base_url.rstrip('/')}/submitDataRequest/"
    progress_url = f"{base_url.rstrip('/')}/getDataRequestProgress/"
    data_url = f"{base_url.rstrip('/')}/getDataFromRequest/"

    resp = session.get(
        submit_url,
        params={
            "datatype": 0,
            "begintime": start_date.strftime("%m/%d/%Y"),
            "endtime": end_date.strftime("%m/%d/%Y"),
            "intervaltype": 0,
            "operationtype": 5,
            "dateType_Category": "default",
            "isZip_CurrentDataType": "false",
            "geometry": json.dumps(geom_4326_dict),
        },
        timeout=timeout_s,
    )
    resp.raise_for_status()
    parsed = resp.json()
    if not isinstance(parsed, list) or not parsed:
        raise RuntimeError(f"Unexpected ClimateSERV job response: {resp.text[:200]}")
    job_id = str(parsed[0])

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        p_resp = session.get(progress_url, params={"id": job_id}, timeout=10.0)
        p_resp.raise_for_status()
        prog = p_resp.json()
        pct = float(prog[0]) if isinstance(prog, list) and prog else 0.0
        if pct >= 100.0:
            d_resp = session.get(data_url, params={"id": job_id}, timeout=timeout_s)
            d_resp.raise_for_status()
            series = _parse_chirps_records(d_resp.json())
            if not series:
                raise RuntimeError("ClimateSERV returned empty CHIRPS dataset.")
            return series
        if pct < 0:
            raise RuntimeError(f"ClimateSERV job {job_id} failed with progress {pct}.")
        time.sleep(0.5)

    raise TimeoutError(f"ClimateSERV CHIRPS job {job_id} timed out after {timeout_s}s.")


def fetch_open_meteo_rainfall(
    session: requests.Session,
    base_url: str,
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    timeout_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch daily ERA5 precipitation fallback from Open-Meteo archive API."""
    resp = session.get(
        base_url,
        params={
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": "precipitation_sum",
            "timezone": "UTC",
        },
        timeout=timeout_s,
    )
    resp.raise_for_status()
    daily = resp.json().get("daily") or {}
    dates = daily.get("time") or []
    rains = daily.get("precipitation_sum") or []
    return [
        {"date": str(d), "rainfall_mm": round(max(0.0, float(r or 0.0)), 2)}
        for d, r in zip(dates, rains)
    ]


def fetch_rainfall_with_fallback(
    session: requests.Session,
    climateserv_url: str,
    open_meteo_url: str,
    geom_4326_dict: dict[str, Any],
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
) -> dict[str, Any]:
    """Fetch daily CHIRPS rainfall and transparently fall back to Open-Meteo if unavailable."""
    source = "chirps"
    fallback_reason: str | None = None
    try:
        series = fetch_chirps_climateserv(session, climateserv_url, geom_4326_dict, start_date, end_date)
    except Exception as exc:
        source = "open-meteo-fallback"
        fallback_reason = str(exc)
        try:
            series = fetch_open_meteo_rainfall(session, open_meteo_url, lat, lon, start_date, end_date)
        except Exception as fb_exc:
            return {
                "source": "unavailable",
                "fallback_reason": f"CHIRPS: {fallback_reason}; Open-Meteo: {fb_exc}",
                "series": [],
                "total_rainfall_mm": 0.0,
                "last_30d_rainfall_mm": 0.0,
                "dry_days_streak": 0,
            }

    total_rain = round(sum(pt["rainfall_mm"] for pt in series), 1)
    last_30 = round(sum(pt["rainfall_mm"] for pt in series[-30:]), 1)
    dry_streak = 0
    for pt in reversed(series):
        if pt["rainfall_mm"] < 1.0:
            dry_streak += 1
        else:
            break

    return {
        "source": source,
        "fallback_reason": fallback_reason,
        "series": series,
        "total_rainfall_mm": total_rain,
        "last_30d_rainfall_mm": last_30,
        "dry_days_streak": dry_streak,
    }
