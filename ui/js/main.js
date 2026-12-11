window.addEventListener("DOMContentLoaded", () => {
  const { escapeHtml, consumeSseStream, createProgressController, initMap, initCounter, initMonitor } = window.TreeApp;

  const apiBase = window.location.protocol === "file:" ? "http://localhost:8000" : "";
  const state = {
    uploadedFile: null,
    lastPredictResponse: null,
    lastMonitorResponse: null,
  };

  const healthBadge = document.getElementById("healthBadge");
  const jumpForm = document.getElementById("jumpForm");
  const jumpInput = document.getElementById("jumpInput");
  const geojsonFileInput = document.getElementById("geojsonFile");
  const fileLabel = document.getElementById("fileLabel");
  const inputSummary = document.getElementById("inputSummary");
  const clearBtn = document.getElementById("clearBtn");

  const tabCounter = document.getElementById("tabCounter");
  const tabMonitor = document.getElementById("tabMonitor");
  const counterControls = document.getElementById("counterControls");
  const monitorControls = document.getElementById("monitorControls");
  const monitorKpiStrip = document.getElementById("monitorKpiStrip");
  const monitorAlertsPanel = document.getElementById("monitorAlertsPanel");
  const monitorChartsGrid = document.getElementById("monitorChartsGrid");

  const mapCtrl = initMap();
  const ctx = {
    apiBase,
    mapCtrl,
    state,
    escapeHtml,
    consumeSseStream,
    createProgressController,
    syncInputState,
  };
  const counterCtrl = initCounter(ctx);
  const monitorCtrl = initMonitor(ctx);

  function syncInputState() {
    const drawnCount = mapCtrl.drawnItems.getLayers().length;
    const hasInput = Boolean(state.uploadedFile) || drawnCount > 0;
    if (state.uploadedFile && drawnCount === 0) {
      inputSummary.textContent = `Ready to upload: ${state.uploadedFile.name}`;
    } else if (state.uploadedFile) {
      inputSummary.textContent = `${state.uploadedFile.name} (${drawnCount} plot${drawnCount === 1 ? "" : "s"})`;
    } else if (drawnCount > 0) {
      inputSummary.textContent = `${drawnCount} drawn polygon${drawnCount === 1 ? "" : "s"} ready.`;
    } else {
      inputSummary.textContent = "No polygons selected yet.";
    }
    counterCtrl.setEnabled(hasInput);
    monitorCtrl.setEnabled(hasInput);
  }

  function switchMode(mode) {
    const isMonitor = mode === "monitor";
    document.body.classList.toggle("mode-monitor", isMonitor);
    document.body.classList.toggle("mode-counter", !isMonitor);
    tabCounter.classList.toggle("active", !isMonitor);
    tabMonitor.classList.toggle("active", isMonitor);
    counterControls.classList.toggle("hidden", isMonitor);
    monitorControls.classList.toggle("hidden", !isMonitor);

    const hasMonitorData = Boolean(state.lastMonitorResponse);
    monitorKpiStrip.classList.toggle("hidden", !isMonitor || !hasMonitorData);
    monitorAlertsPanel.classList.toggle("hidden", !isMonitor || !hasMonitorData);
    monitorChartsGrid.classList.toggle("hidden", !isMonitor || !hasMonitorData);

    setTimeout(() => mapCtrl.map.invalidateSize(), 50);
  }

  tabCounter.addEventListener("click", () => switchMode("counter"));
  tabMonitor.addEventListener("click", () => switchMode("monitor"));

  mapCtrl.map.on(L.Draw.Event.CREATED, (e) => {
    state.uploadedFile = null;
    fileLabel.textContent = "Choose GeoJSON file...";
    geojsonFileInput.value = "";
    mapCtrl.drawnItems.addLayer(e.layer);
    syncInputState();
  });
  mapCtrl.map.on(L.Draw.Event.EDITED, syncInputState);
  mapCtrl.map.on(L.Draw.Event.DELETED, syncInputState);

  geojsonFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    state.uploadedFile = file;
    fileLabel.textContent = file.name;
    mapCtrl.drawnItems.clearLayers();
    try {
      const parsed = JSON.parse(await file.text());
      L.geoJSON(parsed, {
        style: { color: "#38bdf8", weight: 2, fillOpacity: 0.08 },
      }).eachLayer((layer) => mapCtrl.drawnItems.addLayer(layer));
      mapCtrl.fitPolygons();
    } catch {}
    syncInputState();
  });

  clearBtn.addEventListener("click", () => {
    state.uploadedFile = null;
    state.lastPredictResponse = null;
    state.lastMonitorResponse = null;
    geojsonFileInput.value = "";
    fileLabel.textContent = "Choose GeoJSON file...";
    mapCtrl.drawnItems.clearLayers();
    mapCtrl.heatmapGroup.clearLayers();
    mapCtrl.treesGroup.clearLayers();
    counterCtrl.reset();
    monitorCtrl.reset();
    syncInputState();
  });

  jumpForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = jumpInput.value.trim();
    if (!q) return;
    const coordMatch = q.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/);
    if (coordMatch) {
      mapCtrl.map.setView([parseFloat(coordMatch[1]), parseFloat(coordMatch[2])], 18);
      return;
    }
    try {
      const resp = await fetch(
        `https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`
      );
      const items = await resp.json();
      if (items.length > 0) {
        mapCtrl.map.setView([parseFloat(items[0].lat), parseFloat(items[0].lon)], 17);
      }
    } catch {}
  });

  async function checkHealth() {
    try {
      const res = await fetch(`${apiBase}/health`);
      const data = await res.json();
      if (data.model_loaded) {
        healthBadge.textContent = `Ready (${data.device})`;
        healthBadge.className = "badge badge-ok";
        counterCtrl.setHealthPlaceholders(data.model_meta);
      } else {
        healthBadge.textContent = "No checkpoint (Monitor OK)";
        healthBadge.className = "badge badge-warn";
      }
    } catch {
      healthBadge.textContent = "Offline";
      healthBadge.className = "badge badge-err";
    }
  }

  checkHealth();
  syncInputState();
});
