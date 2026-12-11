window.TreeApp = window.TreeApp || {};

window.TreeApp.escapeHtml = function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
};

window.TreeApp.createProgressController = function createProgressController(panelEl, pctFn) {
  const stageEl = panelEl.querySelector(".progress-stage");
  const pctEl = panelEl.querySelector(".progress-pct");
  const fillEl = panelEl.querySelector(".progress-fill");
  const logEl = panelEl.querySelector(".progress-log");
  let lastKey = null;

  return {
    reset() {
      lastKey = null;
      logEl.innerHTML = "";
      fillEl.style.width = "2%";
      pctEl.textContent = "2%";
      stageEl.textContent = "Starting...";
      panelEl.classList.remove("hidden");
    },
    hide() {
      panelEl.classList.add("hidden");
      logEl.innerHTML = "";
    },
    update(evt) {
      const pct = pctFn(evt);
      fillEl.style.width = `${pct}%`;
      pctEl.textContent = `${pct}%`;
      stageEl.textContent = evt.message || evt.stage;

      const stepKey = `${evt.plot_index || 0}:${evt.stage}`;
      const lastLi = logEl.lastElementChild;
      if (lastLi && lastKey === stepKey) {
        lastLi.textContent = `● ${evt.message}`;
      } else {
        if (lastLi && lastLi.classList.contains("active")) {
          lastLi.classList.remove("active");
          lastLi.classList.add("done");
          lastLi.textContent = lastLi.textContent.replace(/^●\s*/, "✓ ");
        }
        const li = document.createElement("li");
        li.className = evt.stage === "plot_done" ? "done" : "active";
        li.textContent = `${evt.stage === "plot_done" ? "✓" : "●"} ${evt.message}`;
        logEl.appendChild(li);
        lastKey = stepKey;
      }
      logEl.scrollTop = logEl.scrollHeight;
    },
    finish(ok, message) {
      const lastLi = logEl.lastElementChild;
      if (lastLi && lastLi.classList.contains("active")) {
        lastLi.classList.remove("active");
        lastLi.classList.add(ok ? "done" : "error");
        lastLi.textContent = lastLi.textContent.replace(/^●\s*/, ok ? "✓ " : "✕ ");
      }
      if (ok) {
        fillEl.style.width = "100%";
        pctEl.textContent = "100%";
      }
      stageEl.textContent = message;
    },
  };
};

window.TreeApp.consumeSseStream = async function consumeSseStream(resp, onProgress) {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = await resp.json();
      detail = errBody.detail || detail;
    } catch {}
    throw new Error(detail);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;

  const dispatchBlock = (block) => {
    if (!block.trim()) return;
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join("\n"));
    if (eventName === "progress") {
      onProgress(payload);
    } else if (eventName === "result") {
      finalResult = payload;
    } else if (eventName === "error") {
      throw new Error(payload.detail || "Streaming error");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    for (const part of parts) dispatchBlock(part);
  }
  if (buffer.trim()) dispatchBlock(buffer);
  if (!finalResult) throw new Error("Stream ended without a final result.");
  return finalResult;
};
