/**
 * app.js – Morocco Drone Monitoring Platform v2.3
 * Fixes:
 *   1. Stats bar updates live on every control change (no refresh needed)
 *   2. Apply button re-streams with current settings
 *   3. Privacy tab: image + video upload modes
 */

const API_URL = "http://127.0.0.1:8000";

// ── Backend connection status ─────────────────────────────────────────────────
async function checkBackendConnection() {
  const dot   = document.getElementById("backendDot");
  const label = document.getElementById("backendLabel");
  if (!dot) return;
  try {
    const res = await fetch(`${API_URL}/`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      dot.style.background   = "#22c55e";
      label.textContent      = "Backend online";
      label.style.color      = "#22c55e";
    } else {
      throw new Error("not ok");
    }
  } catch {
    dot.style.background = "#ef4444";
    label.textContent    = "Backend offline — run: uvicorn backend.app:app --reload";
    label.style.color    = "#ef4444";
  }
}
// Check on load, then every 10 seconds
checkBackendConnection();
setInterval(checkBackendConnection, 10000);
const COLORS  = ["#3b82f6","#10b981","#f59e0b","#ef4444","#8b5cf6","#ec4899"];
const METRIC_LABELS = {
  map50:"mAP@0.5", map50_95:"mAP@0.5:0.95", precision:"Precision",
  recall:"Recall", f1:"F1-Score", speed:"FPS (est.)",
  params:"Parameters (M)", radar:"Radar", scatter:"Accuracy vs Speed",
  curves_map50:"Training Curves – mAP@0.5", curves_loss:"Training Curves – Val Loss",
};

// ── Theme ─────────────────────────────────────────────────────────────────────
const html        = document.documentElement;
const themeToggle = document.getElementById("themeToggle");
const themeIcon   = document.getElementById("themeIcon");
setTheme(localStorage.getItem("droneTheme") || "dark");
themeToggle.addEventListener("click", () => {
  const next = html.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next); localStorage.setItem("droneTheme", next);
  if (benchmarkData && benchmarkChart) renderChart(currentChartType);
});
function setTheme(t) {
  html.dataset.theme = t;
  themeIcon.textContent = t === "dark" ? "☀️" : "🌙";
}

// ── Tabs ──────────────────────────────────────────────────────────────────────
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.add("hidden"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.remove("hidden");
    if (btn.dataset.tab === "benchmark" && !benchmarkLoaded) loadBenchmark();
  });
});

// ══════════════════════════════════════════════════════════════════════════════
// TAB 1 – SURVEILLANCE
// ══════════════════════════════════════════════════════════════════════════════
const map = L.map("map").setView([31.7917, -7.0926], 5.5);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom:19, attribution:"© OpenStreetMap"
}).addTo(map);
let activeCircle  = null;
let currentRegion = null;
let currentRegionData = null;

// ── Live stats updater ────────────────────────────────────────────────────────
// Updates the stats bar IMMEDIATELY whenever any control changes
function updateStatsBar() {
  const model   = document.getElementById("modelSelect").value;
  const mode    = document.getElementById("modeSelect").value;
  const conf    = document.getElementById("confInput").value;
  const privacy = document.getElementById("privacyToggle").checked;
  if (currentRegion) {
    document.getElementById("statRegion").textContent  = currentRegion;
    document.getElementById("statModel").textContent   = model;
    document.getElementById("statMode").textContent    = mode;
    document.getElementById("statConf").textContent    = conf;
    document.getElementById("statPrivacy").textContent = privacy ? "🔒 On" : "Off";
  }
}

// Hook every control to the stats bar updater
["modelSelect","modeSelect","confInput","privacyToggle"].forEach(id => {
  const el = document.getElementById(id);
  const ev = (el.type === "checkbox") ? "change" : "input";
  el.addEventListener(ev, updateStatsBar);
});

async function loadModels(retryCount = 0) {
  const sel = document.getElementById("modelSelect");
  try {
    const res = await fetch(`${API_URL}/models`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    sel.innerHTML = "";
    let firstAvailable = null;

    Object.entries(data).forEach(([id, info]) => {
      const opt = document.createElement("option");
      opt.value = id;
      opt.textContent = `${info.label} (${info.family} ${info.size})`;
      if (!info.available) {
        opt.disabled = true;
        opt.textContent = `${info.label} — weights not found`;
        opt.style.color = "#64748b";
      } else if (!firstAvailable) {
        firstAvailable = id;
      }
      sel.appendChild(opt);
    });

    if (firstAvailable) sel.value = firstAvailable;

    // If NO models available, show a helpful message
    if (!firstAvailable) {
      const opt = document.createElement("option");
      opt.textContent = "No models found — see /debug/models";
      opt.disabled = true;
      sel.insertBefore(opt, sel.firstChild);
      sel.value = "";
    }

    // Update status pill when selection changes
    function updateModelPill() {
      const pill = document.getElementById("modelStatusPill");
      if (!pill) return;
      const chosen = data[sel.value];
      if (!chosen) { pill.style.display="none"; return; }
      pill.style.display = "inline-flex";
      if (chosen.available) {
        pill.className = "model-status-pill available";
        pill.innerHTML = `✓ ${chosen.label} ready`;
      } else {
        pill.className = "model-status-pill unavailable";
        pill.innerHTML = `⚠ ${chosen.label} — weights not found`;
      }
    }
    sel.addEventListener("change", updateModelPill);
    updateModelPill();

  } catch(e) {
    console.warn("Could not load models:", e.message);
    // Show error state and retry
    sel.innerHTML = `<option disabled selected>⚠ Cannot connect to backend</option>`;
    if (retryCount < 5) {
      // Auto-retry every 2 seconds (backend may still be starting up)
      setTimeout(() => loadModels(retryCount + 1), 2000);
    } else {
      sel.innerHTML = `<option disabled selected>Backend offline — run uvicorn</option>`;
    }
  }
}

async function loadRegions() {
  const regions = await fetch(`${API_URL}/regions`).then(r => r.json());
  const total   = Object.keys(regions).length;
  const test    = Object.values(regions).filter(r => r.group === "Test").length;
  document.getElementById("regionCount").textContent =
    test > 0 ? `${total} regions (${test} test)` : `${total} regions`;
  Object.entries(regions).forEach(([name, r]) => {
    const isTest = r.group === "Test";
    const col    = r.has_drone ? "#ef4444" : "#22c55e";
    const marker = L.circleMarker([r.lat, r.lng], {
      radius:9, color:col, fillColor:col, fillOpacity:isTest?.5:.75,
      weight:isTest?1:2, dashArray:isTest?"4 3":null,
    }).addTo(map);
    marker.bindPopup(`<b>${name}</b>${isTest?' <em>[Test]</em>':''}<br>
      Source: ${r.source_type}<br>
      Status: <b style="color:${col}">${r.has_drone?"⚠ Drone":"✓ Clear"}</b>`);
    marker.on("click", () => startStream(name, r));
  });
}

function startStream(regionName, region) {
  currentRegion     = regionName;
  currentRegionData = region;

  const model   = document.getElementById("modelSelect").value;
  const mode    = document.getElementById("modeSelect").value;
  const conf    = document.getElementById("confInput").value;
  const privacy = document.getElementById("privacyToggle").checked;

  // Update stats bar
  updateStatsBar();

  // Alert banner
  const alertEl = document.getElementById("alertBanner");
  if (region.has_drone) {
    alertEl.classList.remove("hidden");
    document.getElementById("alertText").textContent = `⚠ DRONE DETECTED – ${regionName}`;
  } else {
    alertEl.classList.add("hidden");
  }

  const pill = document.getElementById("streamStatus");
  pill.textContent = "● Live"; pill.className = "status-pill live";

  if (activeCircle) map.removeLayer(activeCircle);
  activeCircle = L.circleMarker([region.lat, region.lng], {
    radius:20, color:"#f97316", fillColor:"transparent", weight:3,
  }).addTo(map);
  map.setView([region.lat, region.lng], 8);

  _loadStream(regionName, model, mode, conf, privacy);
  document.getElementById("stopBtn").disabled  = false;
  document.getElementById("applyBtn").disabled = false;
}

function _loadStream(regionName, model, mode, conf, privacy) {
  const url = `${API_URL}/stream/${encodeURIComponent(regionName)}` +
    `?mode=${mode}&conf=${conf}&model_id=${model}&privacy=${privacy}&t=${Date.now()}`;
  document.getElementById("streamBox").innerHTML =
    `<img src="${url}" class="stream-img" alt="Live feed"
       onerror="this.parentElement.innerHTML='<div class=\\'stream-placeholder\\'><span>⚠️</span><p>Video not found — check <code>data/feeds/</code></p></div>'"
     />`;
}

// Apply button: re-streams with current settings without needing to click the map again
document.getElementById("applyBtn").addEventListener("click", () => {
  if (!currentRegion || !currentRegionData) return;
  const model   = document.getElementById("modelSelect").value;
  const mode    = document.getElementById("modeSelect").value;
  const conf    = document.getElementById("confInput").value;
  const privacy = document.getElementById("privacyToggle").checked;
  updateStatsBar();
  _loadStream(currentRegion, model, mode, conf, privacy);
});

document.getElementById("stopBtn").addEventListener("click", () => {
  document.getElementById("streamBox").innerHTML =
    `<div class="stream-placeholder"><span>📍</span><p>Stream stopped</p></div>`;
  document.getElementById("streamStatus").textContent = "Idle";
  document.getElementById("streamStatus").className   = "status-pill";
  document.getElementById("stopBtn").disabled  = true;
  document.getElementById("applyBtn").disabled = true;
  document.getElementById("alertBanner").classList.add("hidden");
  currentRegion = null;
});

document.getElementById("refreshFeedsBtn").addEventListener("click", async () => {
  const btn = document.getElementById("refreshFeedsBtn");
  btn.disabled = true; btn.textContent = "↻ Scanning…";
  try {
    const res = await fetch(`${API_URL}/feeds/refresh`,{method:"POST"}).then(r=>r.json());
    map.eachLayer(l => { if (l instanceof L.CircleMarker) map.removeLayer(l); });
    await loadRegions();
    btn.textContent = `↻ ${res.count} feeds`;
  } catch(e) { btn.textContent = "↻ Refresh feeds"; }
  finally { setTimeout(()=>{ btn.disabled=false; btn.textContent="↻ Refresh feeds"; },2000); }
});

// ══════════════════════════════════════════════════════════════════════════════
// TAB 2 – BENCHMARK
// ══════════════════════════════════════════════════════════════════════════════
let benchmarkData=null, benchmarkLoaded=false, benchmarkChart=null, currentChartType="map50";

async function loadBenchmark() {
  benchmarkLoaded = true;
  try {
    benchmarkData = await fetch(`${API_URL}/benchmark`).then(r=>r.json());
    const rc = benchmarkData._real_count||0;
    const n  = document.getElementById("benchmarkNote");
    const totalPlots = (benchmarkData.models||[]).reduce((s,m)=>s+(m.plots?.length||0),0);
    n.textContent = rc>0
      ? `✓ ${rc}/${benchmarkData.models.length} models · ${totalPlots} validation plots`
      : "⚠ Placeholder data";
    n.className   = `badge ${rc>0?"badge-ok":"badge-warn"}`;
    renderMetricsTable(benchmarkData.models);
    renderChart(currentChartType);
    renderValidationPlots(benchmarkData.models);
  } catch(e){ console.error(e); }
}

const fmt = v => v!=null ? v.toFixed(3) : "–";
function bestInCol(models,key){ const v=models.map(m=>m[key]).filter(v=>v!=null); return v.length?Math.max(...v):null; }

function renderMetricsTable(models) {
  const bests={};
  ["map50","map50_95","precision","recall","f1"].forEach(k=>bests[k]=bestInCol(models,k));
  document.getElementById("metricsTableBody").innerHTML = models.map((m,i)=>{
    const color  = COLORS[i%COLORS.length];
    const isPend = m.is_placeholder && !m.plots_only;
    const badge  = isPend
      ? `<span class="badge-sm badge-pending">⏳ pending</span>`
      : m.plots_only
        ? `<span class="badge-sm badge-plots">📈 plots only</span>`
        : `<span class="badge-sm badge-real">✓ real</span>`;
    const epochs = m.total_epochs ? `<span class="badge-sm">${m.total_epochs} ep</span>` : "";
    const cell   = (k) => {
      if (isPend) return `<td class="num pending-cell">–</td>`;
      return `<td class="num${m[k]===bests[k]?" best":""}">${fmt(m[k])}</td>`;
    };
    return `
    <tr style="border-left:3px solid ${color}${isPend?";opacity:0.55":""}">
      <td><b>${m.label||m.id}</b> ${badge}${epochs}</td>
      ${["map50","map50_95","precision","recall","f1"].map(cell).join("")}
      <td class="num${isPend?" pending-cell":""}">${m.inference_ms?.toFixed(1)??"–"}</td>
      <td class="num">${m.params_M?.toFixed(1)??"–"}</td>
      <td class="num">${m.model_size_MB?.toFixed(1)??"–"}</td>
    </tr>`;
  }).join("");
}


// ── Chart overlay helpers — show messages WITHOUT destroying the canvas ────────
function _showChartOverlay(html) {
  const container = document.querySelector(".chart-container");
  if (!container) return;
  let overlay = container.querySelector(".chart-overlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.className = "chart-overlay";
    overlay.style.cssText = `
      position:absolute; inset:0;
      display:flex; flex-direction:column; align-items:center;
      justify-content:center; gap:1rem; pointer-events:none;
      background: var(--surface2); border-radius:10px;
    `;
    container.style.position = "relative";
    container.appendChild(overlay);
  }
  overlay.innerHTML = html;
  overlay.style.display = "flex";
  // Hide the canvas visually but keep it in the DOM
  const canvas = container.querySelector("canvas");
  if (canvas) canvas.style.visibility = "hidden";
}

function _hideChartOverlay() {
  const container = document.querySelector(".chart-container");
  if (!container) return;
  const overlay = container.querySelector(".chart-overlay");
  if (overlay) overlay.style.display = "none";
  const canvas = container.querySelector("canvas");
  if (canvas) canvas.style.visibility = "visible";
}

function renderChart(type) {
  currentChartType=type;
  const ctx=document.getElementById("benchmarkChart").getContext("2d");
  const models=benchmarkData?.models||[];
  if (benchmarkChart) benchmarkChart.destroy();
  const tc=html.dataset.theme==="dark"?"#e2e8f0":"#0f172a";
  const gc=html.dataset.theme==="dark"?"#334155":"#e2e8f0";
  if (type==="radar")        { renderRadar(ctx,models,tc,gc);  return; }
  if (type==="scatter")      { renderScatter(ctx,models,tc,gc);return; }
  if (type.startsWith("curves")){ renderCurves(ctx,models,type,tc,gc);return; }
  let getVal;
  if      (type==="speed")  getVal=m=>m.fps ?? (m.inference_ms ? +(1000/m.inference_ms).toFixed(1) : null);
  else if (type==="params") getVal=m=>m.params_M;
  else                      getVal=m=>m[type];

  // For speed/scatter: if no data at all, show a helpful empty state
  if ((type==="speed"||type==="scatter") && !(models||[]).some(m=>m.inference_ms)) {
    if (benchmarkChart) { benchmarkChart.destroy(); benchmarkChart = null; }
    // Show overlay WITHOUT touching the canvas element
    _showChartOverlay(`
      <span style="font-size:2.5rem">⚡</span>
      <p style="text-align:center;font-size:.9rem;line-height:1.6;color:var(--text2)">
        No speed data yet.<br>
        Click <b style="color:var(--accent)">⚡ Measure FPS</b> to measure latency
        (~1 min for all models).
      </p>`);
    return;
  }
  _hideChartOverlay();

  const values = models.map((m,i) => {
    const v = getVal(m);
    if (v != null) return v;
    if (m.is_placeholder) return null;
    return null;
  });

  const bgColors = models.map((m,i) =>
    (m.is_placeholder && !m.plots_only) ? COLORS[i%COLORS.length]+"33" : COLORS[i%COLORS.length]+"cc"
  );
  const borderColors = models.map((m,i) => COLORS[i%COLORS.length]);
  const borderDash = models.map(m => (m.is_placeholder && !m.plots_only) ? [6,3] : []);

  benchmarkChart=new Chart(ctx,{type:"bar",data:{labels:models.map(m=>m.label||m.id),
    datasets:[{label:METRIC_LABELS[type],data:values,
      backgroundColor:bgColors, borderColor:borderColors,
      borderWidth:2, borderRadius:6,
      borderDash: borderDash}]},
    options:{responsive:true,
      plugins:{
        legend:{display:false},
        title:{display:true,text:METRIC_LABELS[type],font:{size:15,weight:"bold"},color:tc},
        tooltip:{callbacks:{label: ctx => {
          const m = models[ctx.dataIndex];
          if (m.is_placeholder && !m.plots_only) return "⏳ Training pending — add results.csv";
          const v = ctx.parsed.y;
          return v!=null ? `${METRIC_LABELS[type]}: ${v.toFixed(3)}` : "No data";
        }}}
      },
      scales:{y:{beginAtZero:true,grid:{color:gc},ticks:{color:tc}},
              x:{grid:{display:false},ticks:{color:tc,
                callback: function(val,i) {
                  const m = models[i];
                  return (m.is_placeholder && !m.plots_only)
                    ? (m.label||m.id) + " ⏳"
                    : (m.label||m.id);
                }
              }}}}});
}
function renderCurves(ctx,models,type,tc,gc){
  const key   = type==="curves_map50" ? "map50" : "val_box_loss";
  const label = type==="curves_map50" ? "mAP@0.5" : "Val Box Loss";
  const withC = models.filter(m=>m.curves && m.curves.epoch?.length>0);

  if(!withC.length){
    benchmarkChart=new Chart(ctx,{type:"bar",
      data:{labels:["No curve data yet"],datasets:[{data:[0],backgroundColor:"#33415588"}]},
      options:{plugins:{legend:{display:false},
        title:{display:true,text:"Add results.csv files to see training curves",color:tc}},
        scales:{y:{display:false},x:{ticks:{color:tc},grid:{display:false}}}}});
    return;
  }

  benchmarkChart=new Chart(ctx,{
    type:"line",
    data:{
      datasets: withC.map((m,i)=>({
        label:           m.label||m.id,
        data:            m.curves.epoch.map((ep,j)=>({
                           x: ep,
                           y: m.curves[key]?.[j] ?? null
                         })),
        borderColor:     COLORS[i%COLORS.length],
        backgroundColor: COLORS[i%COLORS.length]+"22",
        borderWidth:     2,
        pointRadius:     m.curves.epoch.length <= 20 ? 4 : 2,
        pointHoverRadius:6,
        tension:         0.3,
        fill:            false,
        spanGaps:        true,
      }))
    },
    options:{
      responsive:true,
      plugins:{
        title:{display:true,text:`Training – ${label}`,
               font:{size:15,weight:"bold"},color:tc},
        legend:{labels:{color:tc, usePointStyle:true}},
        tooltip:{mode:"index", intersect:false}
      },
      scales:{
        x:{
          type:  "linear",          // ← KEY FIX: numeric axis, not categorical
          title: {display:true, text:"Epoch", color:tc},
          grid:  {color:gc},
          ticks: {color:tc, stepSize:1, precision:0},
          min:   1,
        },
        y:{
          title: {display:true, text:label, color:tc},
          grid:  {color:gc},
          ticks: {color:tc},
          beginAtZero: type!=="curves_loss",
        }
      }
    }
  });
}
function renderRadar(ctx,models,tc,gc){
  benchmarkChart=new Chart(ctx,{type:"radar",data:{labels:["mAP@0.5","mAP@0.5:0.95","Precision","Recall","F1"],
    datasets:models.map((m,i)=>({label:m.label||m.id,data:["map50","map50_95","precision","recall","f1"].map(k=>m[k]??0),
      borderColor:COLORS[i%COLORS.length],backgroundColor:COLORS[i%COLORS.length]+"22",
      pointBackgroundColor:COLORS[i%COLORS.length],borderWidth:2}))},
    options:{responsive:true,scales:{r:{min:0,max:1,grid:{color:gc},ticks:{color:tc,backdropColor:"transparent"},pointLabels:{color:tc,font:{size:11}}}},
      plugins:{title:{display:true,text:"Radar – All Metrics",font:{size:15,weight:"bold"},color:tc},legend:{labels:{color:tc}}}}});
}
function renderScatter(ctx,models,tc,gc){
  const valid=models.filter(m=>m.inference_ms&&m.map50);
  benchmarkChart=new Chart(ctx,{type:"bubble",data:{datasets:valid.map((m,i)=>({label:m.label||m.id,
    data:[{x:m.inference_ms,y:m.map50,r:(m.params_M||5)*2}],
    backgroundColor:COLORS[i%COLORS.length]+"99",borderColor:COLORS[i%COLORS.length],borderWidth:2}))},
    options:{responsive:true,plugins:{title:{display:true,text:"Accuracy vs Speed",font:{size:15,weight:"bold"},color:tc},
      legend:{labels:{color:tc}},tooltip:{callbacks:{label:ctx=>{const m=valid[ctx.datasetIndex];return[m.label||m.id,`mAP: ${m.map50?.toFixed(3)}`,`${m.inference_ms?.toFixed(1)}ms`];}}}},
      scales:{x:{title:{display:true,text:"Latency (ms)",color:tc},grid:{color:gc},ticks:{color:tc}},
              y:{title:{display:true,text:"mAP@0.5",color:tc},grid:{color:gc},ticks:{color:tc}}}}});
}
document.querySelectorAll(".chart-btn").forEach(btn=>{
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".chart-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    if(benchmarkData) renderChart(btn.dataset.chart);
  });
});
// ── Validation plots gallery ──────────────────────────────────────────────────
function renderValidationPlots(models) {
  const container = document.getElementById("validationPlotsSection");
  if (!container) return;

  // Only models that have plots
  const withPlots = (models||[]).filter(m => m.plots && m.plots.length > 0);
  const totalModels = (models||[]).length;
  if (!withPlots.length) {
    container.innerHTML = `
      <div class="no-plots-msg">
        <p>📂 No validation plots found yet.<br>
        Place each model's <code>validation_plots/</code> folder at:<br>
        <code>outputs/yolov8s_10epochs/validation_plots/*.png</code><br>
        Both <code>yolo11n</code> and <code>yolov11n</code> folder names are supported.<br>
        Then refresh the page.</p>
      </div>`;
    return;
  }
  // Show info about missing plots
  const missingPlots = (models||[]).filter(m=>!m.plots?.length).map(m=>m.label||m.id);
  if (missingPlots.length > 0) {
    const infoEl = document.createElement("div");
    infoEl.className = "missing-plots-info";
    infoEl.innerHTML = `
      <span>📊 ${withPlots.length}/${totalModels} models have plots.</span>
      <span style="color:var(--warn)">Missing: ${missingPlots.join(", ")}</span>
      <span style="color:var(--text2);font-size:.75rem">
        → Copy <code>validation_plots/*.png</code> from Colab into
        <code>outputs/yolov26n_10epochs/validation_plots/</code>
      </span>`;
    container.prepend(infoEl);
  }

  // Build model selector pills
  const colors = ["#3b82f6","#10b981","#f59e0b","#ef4444","#8b5cf6","#ec4899"];
  let selectedModel = withPlots[0].id;

  function renderGallery(modelId) {
    const m = withPlots.find(m => m.id === modelId);
    if (!m) return;

    // Plot type groups
    const chartPlots  = m.plots.filter(p => p.type === "chart");
    const matrixPlots = m.plots.filter(p => p.type === "matrix");
    const otherPlots  = m.plots.filter(p => p.type !== "chart" && p.type !== "matrix");

    function plotGroup(title, plots) {
      if (!plots.length) return "";
      return `
        <div class="plot-group">
          <h4 class="plot-group-title">${title}</h4>
          <div class="plot-grid">
            ${plots.map(p => `
              <div class="plot-card" onclick="openPlotModal('${p.label}','${API_URL}${p.url}')">
                <img src="${API_URL}${p.url}" alt="${p.label}" loading="lazy"
                     onerror="this.parentElement.style.display='none'"/>
                <span class="plot-label">${p.label}</span>
                <span class="plot-zoom">🔍</span>
              </div>`).join("")}
          </div>
        </div>`;
    }

    document.getElementById("plotGallery").innerHTML =
      plotGroup("Performance Curves", chartPlots) +
      plotGroup("Confusion Matrices", matrixPlots) +
      plotGroup("Other", otherPlots);
  }

  // Model pills
  const pills = withPlots.map((m, i) => {
    const extra = m.plots_only ? ' <span class="badge-sm" style="background:#1e3a5f;color:#93c5fd">plots only</span>' : '';
    return `<button class="plot-model-pill${m.id===selectedModel?" active":""}"
              data-model="${m.id}"
              style="--pill-color:${colors[i%colors.length]}">
              ${m.label || m.id}${extra}
            </button>`;
  }).join("");

  container.innerHTML = `
    <div class="plot-model-selector">${pills}</div>
    <div id="plotGallery"></div>`;

  container.querySelectorAll(".plot-model-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      container.querySelectorAll(".plot-model-pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedModel = btn.dataset.model;
      renderGallery(selectedModel);
    });
  });

  renderGallery(selectedModel);
}

// Lightbox modal for full-size plot view
function openPlotModal(label, dataUri) {
  let modal = document.getElementById("plotModal");
  if (!modal) {
    modal = document.createElement("div");
    modal.id = "plotModal";
    modal.className = "plot-modal";
    modal.innerHTML = `
      <div class="plot-modal-backdrop" onclick="closePlotModal()"></div>
      <div class="plot-modal-content">
        <div class="plot-modal-header">
          <span id="plotModalTitle"></span>
          <button onclick="closePlotModal()" class="plot-modal-close">✕</button>
        </div>
        <img id="plotModalImg" src="" alt=""/>
      </div>`;
    document.body.appendChild(modal);
  }
  document.getElementById("plotModalTitle").textContent = label;
  document.getElementById("plotModalImg").src = dataUri;
  modal.classList.add("open");
}
function closePlotModal() {
  const m = document.getElementById("plotModal");
  if (m) m.classList.remove("open");
}
document.addEventListener("keydown", e => { if (e.key === "Escape") closePlotModal(); });


// ══════════════════════════════════════════════════════════════════════════════
// TAB 3 – PRIVACY SERVICE
// ══════════════════════════════════════════════════════════════════════════════

// Privacy mode tabs (image / video)
document.querySelectorAll(".priv-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".priv-tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    if (btn.dataset.priv === "image") {
      document.getElementById("privImageMode").classList.remove("hidden");
      document.getElementById("privVideoMode").classList.add("hidden");
    } else {
      document.getElementById("privImageMode").classList.add("hidden");
      document.getElementById("privVideoMode").classList.remove("hidden");
    }
  });
});

// ── Image upload ──────────────────────────────────────────────────────────────
const uploadZone = document.getElementById("uploadZone");
const fileInput  = document.getElementById("fileInput");
let anonymizedBlob = null;

document.getElementById("browseLink").addEventListener("click", e=>{e.stopPropagation();fileInput.click();});
uploadZone.addEventListener("click", ()=>fileInput.click());
fileInput.addEventListener("change", ()=>{ if(fileInput.files[0]) handleImageUpload(fileInput.files[0]); });
uploadZone.addEventListener("dragover",  e=>{e.preventDefault();uploadZone.classList.add("dragover");});
uploadZone.addEventListener("dragleave", ()=>uploadZone.classList.remove("dragover"));
uploadZone.addEventListener("drop", e=>{
  e.preventDefault(); uploadZone.classList.remove("dragover");
  if(e.dataTransfer.files[0]) handleImageUpload(e.dataTransfer.files[0]);
});

async function handleImageUpload(file) {
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById("originalBox").innerHTML = `<img src="${e.target.result}" alt="Original"/>`;
  };
  reader.readAsDataURL(file);
  document.getElementById("anonymizedBox").innerHTML =
    `<div style="text-align:center;padding:1.5rem"><div class="spinner"></div><p style="color:var(--text2);font-size:.8rem">Anonymizing…</p></div>`;
  document.getElementById("downloadBtn").classList.add("hidden");
  anonymizedBlob = null;
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API_URL}/anonymize`, {method:"POST", body:form});
    if (!res.ok) throw new Error((await res.text())||`HTTP ${res.status}`);
    anonymizedBlob = await res.blob();
    document.getElementById("anonymizedBox").innerHTML =
      `<img src="${URL.createObjectURL(anonymizedBlob)}" alt="Anonymized"/>`;
    document.getElementById("downloadBtn").classList.remove("hidden");
  } catch(err) {
    document.getElementById("anonymizedBox").innerHTML = `<p class="error">❌ ${err.message}</p>`;
  }
}

document.getElementById("downloadBtn").addEventListener("click", ()=>{
  if (!anonymizedBlob) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(anonymizedBlob); a.download="anonymized.jpg"; a.click();
});

// ── Video upload ──────────────────────────────────────────────────────────────
const videoZone  = document.getElementById("videoUploadZone");
const videoInput = document.getElementById("videoFileInput");
let videoAnonymizedBlob = null;

document.getElementById("videoBrowseLink").addEventListener("click", e=>{e.stopPropagation();videoInput.click();});
videoZone.addEventListener("click", ()=>videoInput.click());
videoInput.addEventListener("change", ()=>{ if(videoInput.files[0]) handleVideoUpload(videoInput.files[0]); });
videoZone.addEventListener("dragover",  e=>{e.preventDefault();videoZone.classList.add("dragover");});
videoZone.addEventListener("dragleave", ()=>videoZone.classList.remove("dragover"));
videoZone.addEventListener("drop", e=>{
  e.preventDefault(); videoZone.classList.remove("dragover");
  if(e.dataTransfer.files[0]) handleVideoUpload(e.dataTransfer.files[0]);
});

async function handleVideoUpload(file) {
  // Show original video
  const origUrl = URL.createObjectURL(file);
  document.getElementById("originalVideo").src = origUrl;
  document.getElementById("videoProcessBox").classList.remove("hidden");
  document.getElementById("videoAnonymizedBox").innerHTML =
    `<div style="text-align:center;padding:1.5rem"><div class="spinner"></div>
     <p style="color:var(--text2);font-size:.8rem">Processing video…<br>
     <small>Each frame is anonymized server-side</small></p></div>`;
  document.getElementById("videoProgress").classList.remove("hidden");
  document.getElementById("downloadVideoBtn").classList.add("hidden");
  videoAnonymizedBlob = null;

  try {
    const form = new FormData();
    form.append("file", file);

    // Use fetch with streaming response to show progress
    const res = await fetch(`${API_URL}/anonymize-video`, {method:"POST", body:form});
    if (!res.ok) {
      const err = await res.text();
      throw new Error(err || `HTTP ${res.status}`);
    }

    // Server returns the processed video as a blob
    videoAnonymizedBlob = await res.blob();

    const anonUrl = URL.createObjectURL(videoAnonymizedBlob);
    document.getElementById("videoAnonymizedBox").innerHTML =
      `<video src="${anonUrl}" class="privacy-video" controls autoplay muted loop></video>`;
    document.getElementById("videoProgress").classList.add("hidden");
    document.getElementById("downloadVideoBtn").classList.remove("hidden");
  } catch(err) {
    document.getElementById("videoAnonymizedBox").innerHTML =
      `<p class="error">❌ ${err.message}</p>`;
    document.getElementById("videoProgress").classList.add("hidden");
  }
}

document.getElementById("downloadVideoBtn").addEventListener("click", ()=>{
  if (!videoAnonymizedBlob) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(videoAnonymizedBlob);
  a.download = "anonymized_video.mp4"; a.click();
});

// ── Measure FPS button ───────────────────────────────────────────────────────
document.getElementById("measureSpeedBtn")?.addEventListener("click", async () => {
  const btn = document.getElementById("measureSpeedBtn");
  btn.disabled = true;
  btn.textContent = "⚡ Measuring…";

  // Show progress overlay on the chart
  _showChartOverlay(`
    <div class="spinner" style="width:36px;height:36px"></div>
    <p style="color:var(--text2);text-align:center;font-size:.88rem">
      Measuring inference speed…<br>
      <small>Running 50 passes per model — please wait</small>
    </p>`);

  try {
    // 5-minute timeout (inference on CPU can be slow)
    const controller = new AbortController();
    const timeout    = setTimeout(() => controller.abort(), 5 * 60 * 1000);
    const res = await fetch(`${API_URL}/benchmark/measure-speed`, {
      method: "POST",
      signal: controller.signal,
    });
    clearTimeout(timeout);

    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    _hideChartOverlay();

    // Reload benchmark to pick up new speed data
    benchmarkLoaded = false;
    await loadBenchmark();

    // Show results in the note badge area
    const note = document.getElementById("benchmarkNote");
    if (note) {
      const count = Object.values(data.results).filter(r=>r.fps).length;
      note.textContent = `✓ Speed measured for ${count} models`;
      note.className   = "badge badge-ok";
    }
  } catch(e) {
    _hideChartOverlay();
    if (e.name === "AbortError") {
      const note = document.getElementById("benchmarkNote");
      if (note) { note.textContent = "⚠ Speed measurement timed out"; note.className = "badge badge-warn"; }
    } else {
      const note = document.getElementById("benchmarkNote");
      if (note) { note.textContent = `⚠ ${e.message}`; note.className = "badge badge-warn"; }
    }
    console.error("Speed measurement failed:", e);
  } finally {
    btn.disabled    = false;
    btn.textContent = "⚡ Measure FPS";
  }
});

// Boot
Promise.all([loadModels(), loadRegions()]);
