"""Agronomic health and anomaly alerts from optical, radar, thermal, and rainfall signals."""

from __future__ import annotations

from typing import Any

import numpy as np


def _recent_vs_baseline(series: list[dict[str, Any]], key: str) -> tuple[float | None, float | None]:
    vals = [float(row[key]) for row in series if row.get(key) is not None]
    if not vals:
        return None, None
    latest = vals[-1]
    if len(vals) == 1:
        return latest, None
    baseline = float(np.median(vals[:-1]))
    return latest, round(latest - baseline, 4)


def evaluate_plot_alerts(
    s2_series: list[dict[str, Any]],
    s1_series: list[dict[str, Any]],
    landsat_series: list[dict[str, Any]],
    rainfall: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Classify plot health status ('healthy' | 'watch' | 'stress') and explainable alerts."""
    alerts: list[dict[str, Any]] = []

    ndvi_latest, ndvi_delta = _recent_vs_baseline(s2_series, "ndvi")
    ndre_latest, ndre_delta = _recent_vs_baseline(s2_series, "ndre")
    ndmi_latest, ndmi_delta = _recent_vs_baseline(s2_series, "ndmi")
    rvi_latest, rvi_delta = _recent_vs_baseline(s1_series, "rvi")
    vh_latest, vh_delta = _recent_vs_baseline(s1_series, "vh_db")
    lst_latest, _ = _recent_vs_baseline(landsat_series, "lst_c")
    rain_30d = float(rainfall.get("last_30d_rainfall_mm") or 0.0)
    dry_streak = int(rainfall.get("dry_days_streak") or 0)

    # 1. Canopy structural loss: simultaneous drop in S1 VH/RVI and S2 NDVI
    if (
        ndvi_delta is not None
        and ndvi_delta <= -0.10
        and ((vh_delta is not None and vh_delta <= -1.2) or (rvi_delta is not None and rvi_delta <= -0.08))
    ):
        alerts.append(
            {
                "severity": "stress",
                "code": "canopy_loss",
                "title": "Possible Canopy Loss / Structural Change",
                "detail": (
                    f"Both Sentinel-2 NDVI ({ndvi_delta:+.2f}) and Sentinel-1 radar "
                    f"({f'VH {vh_delta:+.1f} dB' if vh_delta is not None else f'RVI {rvi_delta:+.2f}'}) dropped vs. period median."
                ),
            }
        )

    # 2. Water / heat stress: low canopy moisture + low rain or elevated LST
    if (
        (ndmi_latest is not None and ndmi_latest < 0.05)
        or (ndmi_delta is not None and ndmi_delta <= -0.07)
    ) and (rain_30d < 25.0 or (lst_latest is not None and lst_latest >= 35.0)):
        alerts.append(
            {
                "severity": "stress",
                "code": "water_heat_stress",
                "title": "Moisture / Heat Stress Signal",
                "detail": (
                    f"Canopy moisture NDMI={ndmi_latest:.2f} with {rain_30d:.1f} mm rain in last 30d"
                    + (f" and Landsat LST={lst_latest:.1f}°C." if lst_latest is not None else ".")
                ),
            }
        )

    # 3. Chlorophyll / nutrient / pest watch: NDRE drop when moisture/rain are adequate
    if ndre_delta is not None and ndre_delta <= -0.06 and rain_30d >= 25.0:
        alerts.append(
            {
                "severity": "watch",
                "code": "chlorophyll_drop",
                "title": "Chlorophyll / Red-Edge Decline",
                "detail": (
                    f"Sentinel-2 NDRE dropped {ndre_delta:+.2f} despite {rain_30d:.1f} mm 30d rainfall "
                    "(check nutrient status or early pest pressure)."
                ),
            }
        )

    # 4. Extended dry spell watch
    if dry_streak >= 21 and not any(a["code"] == "water_heat_stress" for a in alerts):
        alerts.append(
            {
                "severity": "watch",
                "code": "dry_spell",
                "title": "Extended Dry Spell",
                "detail": f"{dry_streak} consecutive days with < 1 mm rainfall ({rain_30d:.1f} mm in last 30d).",
            }
        )

    if not alerts:
        summary_bits = []
        if ndvi_latest is not None:
            summary_bits.append(f"NDVI {ndvi_latest:.2f}")
        if rvi_latest is not None:
            summary_bits.append(f"RVI {rvi_latest:.2f}")
        if lst_latest is not None:
            summary_bits.append(f"LST {lst_latest:.1f}°C")
        summary_bits.append(f"30d rain {rain_30d:.1f} mm")
        alerts.append(
            {
                "severity": "healthy",
                "code": "normal",
                "title": "Canopy & Moisture Within Normal Range",
                "detail": " | ".join(summary_bits),
            }
        )

    if any(a["severity"] == "stress" for a in alerts):
        status = "stress"
    elif any(a["severity"] == "watch" for a in alerts):
        status = "watch"
    else:
        status = "healthy"
    return status, alerts
