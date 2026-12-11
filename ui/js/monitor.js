window.TreeApp = window.TreeApp || {};

window.TreeApp.initMonitor = function initMonitor(ctx) {
  const { apiBase, mapCtrl, state, consumeSseStream, createProgressController, escapeHtml } = ctx;

  const monitorBtn = document.getElementById("monitorBtn");
  const statusEl = document.getElementById("monitorStatus");
  const startInput = document.getElementById("monStartDate");
  const endInput = document.getElementById("monEndDate");
  const maxCloudInput = document.getElementById("monMaxCloud");
  const useTreesInput = document.getElementById("monUseTrees");
  const presetBtns = document.querySelectorAll(".preset-btn");

  const plotsPanel = document.getElementById("monitorPlotsPanel");
  const plotsList = document.getElementById("monitorPlotsList");
  const downloadBtn = document.getElementById("downloadMonitorBtn");

  const kpiStrip = document.getElementById("monitorKpiStrip");
  const alertsPanel = document.getElementById("monitorAlertsPanel");
  const chartsGrid = document.getElementById("monitorChartsGrid");
  const rainSourceBadge = document.getElementById("rainSourceBadge");
  const alertsList = document.getElementById("alertsList");
  const overlaySelect = document.getElementById("indexOverlaySelect");
  const opacitySlider = document.getElementById("monitorOpacity");

  const kpiEls = {
    status: document.getElementById("kpiStatus"),
    meta: document.getElementById("kpiMeta"),
    ndvi: document.getElementById("kpiNdvi"),
    treeNdvi: document.getElementById("kpiTreeNdvi"),
    ndre: document.getElementById("kpiNdre"),
    ndmi: document.getElementById("kpiNdmi"),
    rvi: document.getElementById("kpiRvi"),
    vh: document.getElementById("kpiVh"),
    rain: document.getElementById("kpiRain"),
    lst: document.getElementById("kpiLst"),
  };

  let activePlotIdx = 0;
  let activeIndexOverlay = null;
  const charts = { optical: null, radarThermal: null, rainfall: null };

  function setDatePreset(days) {
    const end = new Date();
    const start = new Date(end.getTime() - days * 86400000);
    endInput.value = end.toISOString().slice(0, 10);
    startInput.value = start.toISOString().slice(0, 10);
  }
  setDatePreset(180);

  presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      presetBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      setDatePreset(parseInt(btn.dataset.days, 10));
    });
  });

  const progress = createProgressController(
    document.getElementById("monitorProgress"),
    (evt) => {
      if (evt.stage === "starting") return 4;
      const total = Math.max(1, evt.plot_total || 1);
      const idx = Math.max(0, (evt.plot_index || 1) - 1);
      const weights = {
        searching_stac: 0.12,
        sentinel2: 0.45,
        sentinel1: 0.70,
        landsat: 0.85,
        rainfall: 0.94,
        analyzing: 0.98,
        plot_done: 1.0,
      };
      let frac = weights[evt.stage] ?? 0.1;
      if ((evt.stage === "sentinel2" || evt.stage === "sentinel1" || evt.stage === "landsat") && evt.total) {
        const base = evt.stage === "sentinel2" ? 0.12 : evt.stage === "sentinel1" ? 0.45 : 0.70;
        const span = evt.stage === "sentinel2" ? 0.33 : evt.stage === "sentinel1" ? 0.25 : 0.15;
        frac = base + span * ((evt.done || 0) / evt.total);
      }
      return Math.min(99, Math.max(4, Math.round(((idx + frac) / total) * 100)));
    }
  );

  function setStatus(text, kind = "") {
    statusEl.textContent = text;
    statusEl.className = "status-msg" + (kind ? ` ${kind}` : "");
  }

  function fmtNum(v, digits = 2, suffix = "") {
    return v === null || v === undefined ? "—" : `${Number(v).toFixed(digits)}${suffix}`;
  }

  function renderSpatialOverlay(plot) {
    mapCtrl.indexGroup.clearLayers();
    activeIndexOverlay = null;
    const key = overlaySelect.value;
    if (key === "none" || !plot.overlays?.[key]) return;
    const ov = plot.overlays[key];
    const [west, south, east, north] = ov.bounds_4326;
    activeIndexOverlay = L.imageOverlay(
      `data:${ov.content_type};base64,${ov.image_base64}`,
      [[south, west], [north, east]],
      { opacity: parseFloat(opacitySlider.value), interactive: false }
    ).addTo(mapCtrl.indexGroup);
  }

  function destroyCharts() {
    Object.keys(charts).forEach((k) => {
      if (charts[k]) {
        charts[k].destroy();
        charts[k] = null;
      }
    });
  }

  function renderCharts(plot) {
    destroyCharts();
    const s2 = plot.sentinel2 || [];
    const s1 = plot.sentinel1 || [];
    const ls = plot.landsat || [];
    const rain = plot.rainfall?.series || [];

    document.getElementById("s2CountLabel").textContent = `${s2.length} clear scenes`;
    document.getElementById("s1LsCountLabel").textContent = `${s1.length} S1 / ${ls.length} LS`;
    document.getElementById("rainTotalLabel").textContent = `${plot.summary.total_rainfall_mm} mm total`;

    const commonOpts = {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", boxWidth: 10, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 6 }, grid: { color: "#1e293b" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
      },
    };

    const s2Datasets = [
      { label: "NDVI", data: s2.map((r) => r.ndvi), borderColor: "#22c55e", tension: 0.25, pointRadius: 2 },
      { label: "NDRE", data: s2.map((r) => r.ndre), borderColor: "#eab308", tension: 0.25, pointRadius: 2 },
      { label: "NDMI", data: s2.map((r) => r.ndmi), borderColor: "#38bdf8", tension: 0.25, pointRadius: 2 },
    ];
    if (s2.some((r) => r.tree_ndvi !== null && r.tree_ndvi !== undefined)) {
      s2Datasets.push({
        label: "Tree NDVI",
        data: s2.map((r) => r.tree_ndvi),
        borderColor: "#86efac",
        borderDash: [4, 4],
        tension: 0.25,
        pointRadius: 2,
      });
    }
    charts.optical = new Chart(document.getElementById("chartOptical"), {
      type: "line",
      data: { labels: s2.map((r) => r.date), datasets: s2Datasets },
      options: commonOpts,
    });

    const rtDates = Array.from(new Set([...s1.map((r) => r.date), ...ls.map((r) => r.date)])).sort();
    const s1ByDate = Object.fromEntries(s1.map((r) => [r.date, r.rvi]));
    const lsByDate = Object.fromEntries(ls.map((r) => [r.date, r.lst_c]));

    charts.radarThermal = new Chart(document.getElementById("chartRadarThermal"), {
      type: "line",
      data: {
        labels: rtDates,
        datasets: [
          {
            label: "S1 RVI",
            data: rtDates.map((d) => s1ByDate[d] ?? null),
            borderColor: "#a855f7",
            yAxisID: "y",
            spanGaps: true,
            pointRadius: 2,
          },
          {
            label: "Landsat LST (°C)",
            data: rtDates.map((d) => lsByDate[d] ?? null),
            borderColor: "#f97316",
            yAxisID: "y1",
            spanGaps: true,
            pointRadius: 3,
          },
        ],
      },
      options: {
        ...commonOpts,
        scales: {
          x: commonOpts.scales.x,
          y: { position: "left", ticks: { color: "#c084fc" }, grid: { color: "#1e293b" } },
          y1: { position: "right", ticks: { color: "#fb923c" }, grid: { drawOnChartArea: false } },
        },
      },
    });

    charts.rainfall = new Chart(document.getElementById("chartRainfall"), {
      type: "bar",
      data: {
        labels: rain.map((r) => r.date),
        datasets: [{ label: "Rain (mm)", data: rain.map((r) => r.rainfall_mm), backgroundColor: "#38bdf8" }],
      },
      options: commonOpts,
    });
  }

  function selectPlot(idx) {
    const data = state.lastMonitorResponse;
    if (!data?.plots?.[idx]) return;
    activePlotIdx = idx;
    const plot = data.plots[idx];
    const s = plot.summary;

    kpiEls.status.textContent = plot.status.toUpperCase();
    kpiEls.status.style.color =
      plot.status === "healthy" ? "#4ade80" : plot.status === "watch" ? "#fbbf24" : "#f87171";
    kpiEls.meta.textContent =
      `${s.area_ha} ha` + (s.tree_count !== null ? ` • ${s.tree_count} trees` : "");
    kpiEls.ndvi.textContent = fmtNum(s.latest_ndvi);
    kpiEls.treeNdvi.textContent = `Tree-masked: ${fmtNum(s.latest_tree_ndvi)}`;
    kpiEls.ndre.textContent = fmtNum(s.latest_ndre);
    kpiEls.ndmi.textContent = fmtNum(s.latest_ndmi);
    kpiEls.rvi.textContent = fmtNum(s.latest_rvi);
    kpiEls.vh.textContent = `VH: ${fmtNum(s.latest_vh_db, 1, " dB")}`;
    kpiEls.rain.textContent = `${fmtNum(s.last_30d_rainfall_mm, 1, " mm")}`;
    kpiEls.lst.textContent = `LST: ${fmtNum(s.latest_lst_c, 1, " °C")}`;

    rainSourceBadge.textContent = s.rainfall_source === "chirps" ? "CHIRPS" : s.rainfall_source;
    rainSourceBadge.className = "badge " + (s.rainfall_source === "chirps" ? "badge-ok" : "badge-warn");

    alertsList.innerHTML = "";
    plot.alerts.forEach((a) => {
      const div = document.createElement("div");
      div.className = `alert-card ${a.severity}`;
      div.innerHTML = `<strong>${escapeHtml(a.title)}</strong><span>${escapeHtml(a.detail)}</span>`;
      alertsList.appendChild(div);
    });

    plotsList.querySelectorAll(".plot-item").forEach((el, i) => {
      el.classList.toggle("selected", i === idx);
    });

    renderSpatialOverlay(plot);
    renderCharts(plot);
    if (data.polygons?.features?.[idx]) {
      mapCtrl.map.fitBounds(L.geoJSON(data.polygons.features[idx]).getBounds(), { padding: [25, 25], maxZoom: 18 });
    }
  }

  function renderMonitorDashboard(data) {
    state.lastMonitorResponse = data;
    plotsList.innerHTML = "";

    data.plots.forEach((plot, idx) => {
      const label = plot.properties?.plot_name || plot.properties?.name || `Plot #${plot.poly_id}`;
      const item = document.createElement("div");
      item.className = "plot-item";
      item.innerHTML = `<span>${escapeHtml(label)}</span><span class="plot-count">${escapeHtml(plot.status)}</span>`;
      item.addEventListener("click", () => selectPlot(idx));
      plotsList.appendChild(item);
    });

    plotsPanel.classList.remove("hidden");
    kpiStrip.classList.remove("hidden");
    alertsPanel.classList.remove("hidden");
    chartsGrid.classList.remove("hidden");

    selectPlot(0);
    setTimeout(() => mapCtrl.map.invalidateSize(), 50);
  }

  overlaySelect.addEventListener("change", () => {
    const plot = state.lastMonitorResponse?.plots?.[activePlotIdx];
    if (plot) renderSpatialOverlay(plot);
  });

  opacitySlider.addEventListener("input", () => {
    if (activeIndexOverlay) activeIndexOverlay.setOpacity(parseFloat(opacitySlider.value));
  });

  monitorBtn.addEventListener("click", async () => {
    monitorBtn.disabled = true;
    progress.reset();
    setStatus("Streaming satellite monitoring...");

    try {
      const qs = new URLSearchParams({
        start_date: startInput.value,
        end_date: endInput.value,
        max_cloud_pct: maxCloudInput.value || "60",
      }).toString();

      let resp;
      if (state.uploadedFile && mapCtrl.drawnItems.getLayers().length === 0) {
        const formData = new FormData();
        formData.append("file", state.uploadedFile);
        resp = await fetch(`${apiBase}/monitor/upload/stream?${qs}`, { method: "POST", body: formData });
      } else {
        const payload = {
          geojson: mapCtrl.drawnItems.toGeoJSON(),
          trees: useTreesInput.checked ? state.lastPredictResponse?.trees || null : null,
          start_date: startInput.value,
          end_date: endInput.value,
          max_cloud_pct: parseInt(maxCloudInput.value || "60", 10),
        };
        resp = await fetch(`${apiBase}/monitor/stream?${qs}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }

      const body = await consumeSseStream(resp, (evt) => progress.update(evt));
      progress.finish(true, `Done — monitored ${body.plots.length} plot(s)`);
      renderMonitorDashboard(body);
      setStatus(`Monitoring complete (${body.start_date} to ${body.end_date}).`, "ok");
    } catch (err) {
      progress.finish(false, `Failed: ${err.message}`);
      setStatus(`Error: ${err.message}`, "error");
    } finally {
      ctx.syncInputState();
    }
  });

  downloadBtn.addEventListener("click", () => {
    if (!state.lastMonitorResponse) return;
    const blob = new Blob([JSON.stringify(state.lastMonitorResponse, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "field_monitoring_report.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  return {
    setEnabled(hasInput) {
      monitorBtn.disabled = !hasInput;
    },
    reset() {
      mapCtrl.indexGroup.clearLayers();
      activeIndexOverlay = null;
      destroyCharts();
      plotsPanel.classList.add("hidden");
      kpiStrip.classList.add("hidden");
      alertsPanel.classList.add("hidden");
      chartsGrid.classList.add("hidden");
      progress.hide();
      setStatus("");
    },
  };
};
