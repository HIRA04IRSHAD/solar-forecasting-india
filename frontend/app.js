// Solar forecasting dashboard. Plain JS + Chart.js, talks to the FastAPI backend.
const MODEL_COLORS = {
  lightgbm: "#1a7f37", xgboost: "#f2a600", hist_gb: "#00a3a3", random_forest: "#e8590c",
  ridge: "#6a4ce2", mlp: "#d6336c", lstm: "#0f3d24",
};
const COLORS = {
  actual: "#191919",
  selected: "#1a7f37",
  climatology: "#f2a600",
  smart_persistence: "#00a3a3",
  persistence: "#e8590c",
  oracle_weather: "#6a4ce2",
  ifs: "#6a4ce2",
  hybrid: "#0b5394",
  clear_sky: "#b5b5b5",
  muted: "#c9c9c9",
  band: "rgba(26,127,55,0.16)",
};
const BASE_LABELS = {
  climatology: "Climatology",
  persistence: "Persistence",
  smart_persistence: "Smart persistence",
  oracle_weather: "Oracle weather (IFS stand-in)",
};
const BASELINES = ["climatology", "persistence", "smart_persistence"];
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];

Chart.defaults.font.family = 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif';
Chart.defaults.color = "#666666";
Chart.defaults.borderColor = "#e7e7e7";
Chart.defaults.plugins.legend.labels.boxWidth = 14;
Chart.defaults.plugins.legend.labels.boxHeight = 3;
Chart.defaults.plugins.tooltip.backgroundColor = "#191919";
Chart.defaults.elements.point.radius = 0;
Chart.defaults.elements.point.hoverRadius = 4;
Chart.defaults.elements.line.borderWidth = 2;
Chart.defaults.maintainAspectRatio = false;
// White background so charts exported into the report are readable.
Chart.register({
  id: "whiteBg",
  beforeDraw(chart) {
    const { ctx, width, height } = chart;
    ctx.save(); ctx.globalCompositeOperation = "destination-over";
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, width, height); ctx.restore();
  },
});

const $ = (id) => document.getElementById(id);
const state = { tab: "live", model: "lightgbm", city: "Delhi", horizon: 24, start: "2025-06-01", unit: "wm2" };
// Scaling: errors in W/m2 or as % of the average daytime GHI (nRMSE); skill always as % lower error
const pctMode = () => state.unit === "pct";
const errKey = () => (pctMode() ? "nRMSE_pct" : "RMSE");
const errUnit = () => (pctMode() ? "% of average GHI" : "W/m2");
const errAxis = (what = "RMSE") => `${what} (${errUnit()})`;
const errTip = (c) => `${c.dataset.label}: ${c.raw == null ? "n/a" : c.raw.toFixed(1)} ${pctMode() ? "%" : "W/m2"}`;
const pctBetter = (s) => (s == null ? "" : `${Math.round(s * 100) || 0}%`);
const charts = {};
let meta = null;

const label = (m) => (meta.models[m] ? meta.models[m].label : BASE_LABELS[m] || m);
const liveModel = () => (meta.models[state.model].live ? state.model : "lightgbm");
const scopeCity = () => (state.city === "all" ? null : state.city);
const qs = (o) => Object.entries(o).filter(([, v]) => v != null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

function draw(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
  dataTools(id);
  return charts[id];
}

// ------------------------------------------------------------- numbers + CSV under every chart
// Builds a table and a CSV straight from the chart's own data, so every graph can be read as numbers.
const CSV_NAMES = { "10%": "10% (low end)", "10 to 90% band": "90% (high end)" };
const colName = (ds) => CSV_NAMES[ds.label] || ds.label;

function chartRows(ch) {
  const ds = ch.data.datasets;
  const pts = (d) => d.data.length && d.data[0] !== null && typeof d.data[0] === "object";
  if (ds.some(pts)) {                                   // scatter: one row per point
    const head = ["Series", "x", "y"];
    const rows = [];
    ds.forEach((d) => d.data.forEach((p) => p && rows.push([colName(d), p.x, p.y])));
    const xt = ch.options.scales?.x?.title?.text, yt = ch.options.scales?.y?.title?.text;
    if (xt) head[1] = xt;
    if (yt) head[2] = yt;
    return { head, rows };
  }
  const head = ["", ...ds.map(colName)];
  const rows = ch.data.labels.map((l, i) => [l, ...ds.map((d) => d.data[i])]);
  return { head, rows };
}

const cellTxt = (v) => (v == null || (typeof v === "number" && !isFinite(v)) ? "" :
  typeof v === "number" ? (Number.isInteger(v) ? String(v) : Math.abs(v) < 2 ? v.toFixed(3) : v.toFixed(1)) : String(v));

function chartCsv(id) {
  const { head, rows } = chartRows(charts[id]);
  const q = (v) => { const t = String(v ?? ""); return /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t; };
  const csv = [head, ...rows.map((r) => r.map(cellTxt))].map((r) => r.map(q).join(",")).join("\n");
  const title = $(id).closest(".card")?.querySelector("h2")?.textContent.trim() || id;
  const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  const name = `${slug}${slug.includes(state.city.toLowerCase()) ? "" : `_${state.city.toLowerCase()}`}${state.tab === "eval" || state.tab === "external" ? `_${state.unit}` : ""}.csv`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function renderChartTable(id) {
  const box = $(`${id}-tbl`);
  if (!box || box.hidden) return;
  const { head, rows } = chartRows(charts[id]);
  const MAX = 300;
  box.innerHTML = `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` +
    rows.slice(0, MAX).map((r) => `<tr>${r.map((v) => `<td>${cellTxt(v)}</td>`).join("")}</tr>`).join("") +
    "</tbody></table>" + (rows.length > MAX ? `<p class="note">First ${MAX} of ${rows.length} rows shown. Download CSV for all of them.</p>` : "");
}

function dataTools(id) {
  const box = $(id).closest(".chart-box");
  if (!box) return;
  if (!$(`${id}-tools`)) {
    const bar = document.createElement("div");
    bar.className = "data-tools"; bar.id = `${id}-tools`;
    bar.innerHTML = `<button class="btn small" type="button">Show numbers</button>` +
                    `<button class="btn small" type="button">Download CSV</button>`;
    const tbl = document.createElement("div");
    tbl.className = "table-scroll chart-table"; tbl.id = `${id}-tbl`; tbl.hidden = true;
    box.after(bar, tbl);
    const [show, dl] = bar.querySelectorAll("button");
    show.onclick = () => { tbl.hidden = !tbl.hidden; show.textContent = tbl.hidden ? "Show numbers" : "Hide numbers"; renderChartTable(id); };
    dl.onclick = () => chartCsv(id);
  }
  renderChartTable(id);                                  // keep an open table in step with the chart
}

const line = (lbl, data, color, extra = {}) =>
  ({ label: lbl, data, borderColor: color, backgroundColor: color, tension: 0.25, spanGaps: false, ...extra });
const hoverOpts = { mode: "index", intersect: false };
const wm2 = (c) => `${c.dataset.label}: ${c.raw == null ? "n/a" : Math.round(c.raw)} W/m2`;

const nowLine = {
  id: "nowLine",
  afterDatasetsDraw(chart, _a, opts) {
    if (opts.index == null) return;
    const x = chart.scales.x.getPixelForValue(opts.index);
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = "#474747"; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = "#474747"; ctx.font = "12px system-ui";
    ctx.fillText("now", x + 4, top + 12);
    ctx.restore();
  },
};

function shortTime(s) {
  const [d, t] = s.split(/[ T]/);
  const [, m, day] = d.split("-");
  return `${day} ${MONTHS[+m - 1]} ${t.slice(0, 5)}`;
}

function fillNames() {
  document.querySelectorAll(".model-name").forEach((e) => (e.textContent = label(state.tab === "live" ? liveModel() : state.model)));
  document.querySelectorAll(".err-unit").forEach((e) => (e.textContent = errUnit()));
  document.querySelectorAll(".h-name").forEach((e) => (e.textContent = `${state.horizon} h ahead`));
  document.querySelectorAll(".scope").forEach((e) => (e.textContent = `(${state.city === "all" ? "all 5 cities" : state.city})`));
  const note = $("model-note");
  if (state.tab === "live" && !meta.models[state.model].live) {
    note.hidden = false;
    note.textContent = "The LSTM needs PyTorch, which is too large for the free server, so it is evaluated offline only. Live forecasts below use LightGBM. See the LSTM's scores in Model evaluation.";
  } else note.hidden = true;
}

// ------------------------------------------------------------- live tab
// The browser fetches live weather from Open-Meteo itself (free, no key) and sends it to
// the API, which runs the models. Shared cloud servers get rate-limited by Open-Meteo, so
// the server only fetches on its own as a fallback.
const OM = "https://api.open-meteo.com/v1/forecast";
const OM_VARS = "shortwave_radiation,cloud_cover,precipitation,temperature_2m,dew_point_2m," +
                "wind_speed_10m,wind_direction_10m,surface_pressure";
const liveCache = {};
async function liveForecast(city) {
  const hit = liveCache[city];
  if (hit && Date.now() - hit.t < 10 * 60e3) return hit.d;
  const [lat, lon] = meta.cities[city];
  const base = `${OM}?latitude=${lat}&longitude=${lon}&timezone=GMT&wind_speed_unit=ms`;
  let d;
  try {
    const [w, ifs] = await Promise.all([
      fetch(`${base}&hourly=${OM_VARS}&past_days=4&forecast_days=3`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch(`${base}&hourly=shortwave_radiation,cloud_cover&past_days=1&forecast_days=3&models=ecmwf_ifs025,gfs_global,icon_global`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    const r = await fetch("/api/live", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city, hourly: w.hourly, ifs_hourly: ifs ? ifs.hourly : null }),
    });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    d = await r.json();
  } catch (e) {
    console.warn("browser weather fetch failed, asking the server instead", e);
    d = await api(`/api/live?city=${city}`);
  }
  liveCache[city] = { t: Date.now(), d };
  return d;
}

async function loadLive() {
  $("live-status").textContent = "Fetching live weather and running the models...";
  let d;
  try {
    d = await liveForecast(state.city);
  } catch (e) {
    $("live-status").textContent = `Live forecast unavailable: ${e.message}`;
    return;
  }
  const mk = liveModel();
  $("t-issue").textContent = shortTime(d.issue_time_ist);
  $("t-energy").textContent = d.next24_kwh[mk].toFixed(2);
  $("t-cloud").textContent = Math.round(d.now.cloud_pct);
  $("t-temp").textContent = `${d.now.temp_c} C / ${d.now.rh}%`;

  const obs = d.observed, fc = d.forecast;
  const labels = [...obs.map((o) => o.time_ist), ...fc.map((f) => f.time_ist)].map(shortTime);
  const pad = (arr) => [...obs.map(() => null), ...arr];
  const lastObs = obs.length ? obs[obs.length - 1].ghi : null;
  const joinPad = (arr) => [...obs.map((_, i) => (i === obs.length - 1 ? lastObs : null)), ...arr];
  const sel = (f) => f.models[mk];
  const hyb = fc.length && fc[0].models.hybrid ? (f) => f.models.hybrid : null;
  const hybLabel = d.hybrid_kind === "ifs" ? "Hybrid (ours + IFS)" : "Hybrid (ours + IFS, GFS, ICON)";
  const timeScales = {
    x: { ticks: { maxTicksLimit: 12, maxRotation: 0 }, grid: { display: false } },
    y: { beginAtZero: true, title: { display: true, text: "GHI (W/m2)" } },
  };
  draw("c-live", {
    type: "line",
    data: {
      labels,
      datasets: [
        line("Observed", [...obs.map((o) => o.ghi), ...fc.map(() => null)], COLORS.actual),
        line("Clear sky", [...obs.map((o) => o.clear_sky), ...fc.map((f) => f.clear_sky)], COLORS.clear_sky, { borderDash: [5, 4], borderWidth: 1.5 }),
        line("10%", pad(fc.map((f) => sel(f).q10)), "transparent", { pointHoverRadius: 0 }),
        line("10 to 90% band", pad(fc.map((f) => sel(f).q90)), "transparent", { fill: "-1", backgroundColor: COLORS.band, pointHoverRadius: 0 }),
        line(label(mk), joinPad(fc.map((f) => sel(f).pred)), COLORS.selected, { borderWidth: 2.5 }),
        ...(hyb ? [line(hybLabel, joinPad(fc.map((f) => hyb(f).pred)), COLORS.hybrid, { borderWidth: 3 })] : []),
        line("ECMWF IFS", pad(fc.map((f) => f.ifs)), COLORS.ifs),
        line("Climatology", pad(fc.map((f) => f.climatology)), COLORS.climatology, { borderWidth: 1.5 }),
        line("Smart persistence", pad(fc.map((f) => f.smart_persistence)), COLORS.smart_persistence, { borderWidth: 1.5, hidden: true }),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: {
        nowLine: { index: obs.length - 1 },
        legend: { labels: { filter: (i) => i.text !== "10%" } },
        tooltip: { filter: (i) => i.dataset.label !== "10%" && i.raw != null, callbacks: { label: wm2 } },
      },
      scales: timeScales,
    },
    plugins: [nowLine],
  });

  const live = Object.keys(meta.models).filter((m) => meta.models[m].live);
  draw("c-live-all", {
    type: "line",
    data: {
      labels: fc.map((f) => shortTime(f.time_ist)),
      datasets: [
        ...live.map((m) => line(label(m), fc.map((f) => f.models[m].pred), MODEL_COLORS[m],
          { borderWidth: m === mk ? 3 : 1.5 })),
        ...(hyb ? [line(hybLabel, fc.map((f) => hyb(f).pred), COLORS.hybrid, { borderWidth: 3 })] : []),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: wm2 } } },
      scales: timeScales,
    },
  });

  $("live-status").textContent =
    `Inputs: ${d.source}. Lead times 2 to 48 h use the model trained for the next horizon up (1, 6, 12, 24, 48 h).` +
    (hyb ? ` The hybrid adds the weather models' own GHI and cloud forecasts to our inputs; in the 2025 test it beat raw ECMWF IFS at every horizon (see the vs IFS tab).`
         : " Weather-model forecasts were unavailable, so the hybrid is not shown.");

  liveAccuracy(d.recent_accuracy, mk, live);

  const rows = fc.filter((f) => f.clear_sky >= 50);
  const n = (v) => (v == null ? "n/a" : Math.round(v));
  const others = live.filter((m) => m !== mk);
  $("tbl-live").innerHTML =
    `<thead><tr><th>Time (IST)</th><th>Lead (h)</th><th>${label(mk)}</th><th>10 to 90%</th>` +
    (hyb ? `<th>${hybLabel}</th><th>Hybrid 10 to 90%</th>` : "") +
    others.map((m) => `<th>${label(m)}</th>`).join("") +
    "<th>ECMWF IFS</th><th>Climatology</th><th>Clear sky</th></tr></thead><tbody>" +
    rows.map((f) => `<tr><td>${shortTime(f.time_ist)}</td><td>${f.lead}</td><td><b>${n(sel(f).pred)}</b></td>` +
      `<td>${n(sel(f).q10)} to ${n(sel(f).q90)}</td>` +
      (hyb ? `<td><b>${n(hyb(f).pred)}</b></td><td>${n(hyb(f).q10)} to ${n(hyb(f).q90)}</td>` : "") +
      others.map((m) => `<td>${n(f.models[m].pred)}</td>`).join("") +
      `<td>${n(f.ifs)}</td><td>${n(f.climatology)}</td><td>${n(f.clear_sky)}</td></tr>`).join("") +
    "</tbody>";
}

// Live score: forecasts re-issued 6 to 24 h ago vs Open-Meteo's past radiation (see live.py)
function liveAccuracy(a, mk, live) {
  const head = $("live-acc-headline"), tbl = $("tbl-live-acc");
  if (!a || !a.rmse || a.rmse[mk] == null) {
    head.textContent = "Not enough past weather data came back to score the recent forecasts this time.";
    tbl.innerHTML = "";
    return;
  }
  const BASE = { climatology: "Climatology", persistence: "Persistence, same hour yesterday", smart_persistence: "Smart persistence" };
  const best = a.baselines.filter((b) => a.rmse[b] != null).sort((x, y) => a.rmse[x] - a.rmse[y])[0];
  const cut = 1 - a.rmse[mk] / a.rmse[best];
  const pct = Math.round(Math.abs(cut) * 100);
  head.textContent =
    `${label(mk)}: RMSE ${Math.round(a.rmse[mk])} W/m2 over ${a.n_forecasts} daytime forecasts, ` +
    (pct === 0 ? `level with the best baseline (${BASE[best]}, ${Math.round(a.rmse[best])} W/m2).`
      : `${pct}% ${cut > 0 ? "lower" : "higher"} than the best baseline (${BASE[best]}, ${Math.round(a.rmse[best])} W/m2).`);
  const r = (v) => (v == null ? "n/a" : Math.round(v));
  const row = (name, key, bold) =>
    `<tr${bold ? ' class="sel"' : ""}><td>${bold ? `<b>${name}</b>` : name}</td><td>${r(a.rmse[key])}</td>` +
    `<td>${r(a.mae[key])}</td><td>${a.bias[key] == null ? "n/a" : (a.bias[key] > 0 ? "+" : "") + Math.round(a.bias[key])}</td></tr>`;
  const models = [mk, ...live.filter((m) => m !== mk && a.rmse[m] != null)];
  tbl.innerHTML =
    "<thead><tr><th>Forecast</th><th>RMSE (W/m2)</th><th>MAE (W/m2)</th><th>Bias (W/m2, + = too high)</th></tr></thead><tbody>" +
    models.map((m) => row(label(m), m, m === mk)).join("") +
    a.baselines.filter((b) => a.rmse[b] != null).map((b) => row(`${BASE[b]} (baseline)`, b, false)).join("") +
    "</tbody>";
}

// ------------------------------------------------------------- evaluation tab
async function loadEval() {
  const city = scopeCity();
  const cities = Object.keys(meta.cities);
  const [m, imp, byCity, byMonth, byHour, sc] = await Promise.all([
    api(`/api/metrics?${qs({ city })}`),
    api(`/api/importance?${qs({ horizon: state.horizon, model: state.model, top: 12 })}`),
    Promise.all(cities.map((c) => api(`/api/metrics?${qs({ city: c })}`))),
    api(`/api/error_breakdown?${qs({ model: state.model, horizon: state.horizon, city, by: "month" })}`),
    api(`/api/error_breakdown?${qs({ model: state.model, horizon: state.horizon, city, by: "hour" })}`),
    api(`/api/scatter?${qs({ model: state.model, horizon: state.horizon, city })}`),
  ]);
  const H = meta.horizons;
  const ML = Object.keys(meta.models);
  const get = (rows, model, h, key) => rows.find((r) => r.model === model && r.horizon === h)?.[key];
  const by = (rows, model, key) => H.map((h) => get(rows, model, h, key));
  const mk = state.model, hz = state.horizon;

  // headline tiles
  const rm = get(m, mk, hz, "RMSE");
  const bestBase = BASELINES.reduce((a, b) => (get(m, b, hz, "RMSE") < get(m, a, hz, "RMSE") ? b : a));
  const skillBest = 1 - rm / get(m, bestBase, hz, "RMSE");
  const ranked = ML.slice().sort((a, b) => get(m, a, hz, "RMSE") - get(m, b, hz, "RMSE"));
  $("eval-tiles").innerHTML = [
    ["RMSE", pctMode() ? `${get(m, mk, hz, "nRMSE_pct").toFixed(1)} <small>% of average GHI</small>` : `${rm.toFixed(1)} <small>W/m2</small>`],
    ["Lower error than best baseline", `${pctBetter(skillBest)} <small>vs ${BASE_LABELS[bestBase].toLowerCase()}</small>`],
    ["R2", get(m, mk, hz, "R2").toFixed(3)],
    ["Rank among the models", `${ranked.indexOf(mk) + 1} <small>of ${ML.length}</small>`],
  ].map(([k, v]) => `<div class="tile"><div class="tile-label">${k}, ${hz} h</div><div class="tile-value">${v}</div></div>`).join("");

  // all models compared at the chosen horizon
  const cmp = [...ML, ...BASELINES].map((x) => ({ x, v: get(m, x, hz, errKey()) })).sort((a, b) => a.v - b.v);
  draw("c-compare", {
    type: "bar",
    data: {
      labels: cmp.map((c) => label(c.x)),
      datasets: [{
        label: errAxis(), data: cmp.map((c) => c.v), borderRadius: 4, borderSkipped: "start",
        backgroundColor: cmp.map((c) => (c.x === mk ? COLORS.selected : BASELINES.includes(c.x) ? "#9c9c9c" : COLORS.muted)),
      }],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `RMSE ${c.raw.toFixed(1)} ${pctMode() ? "%" : "W/m2"}` } } },
      scales: { x: { beginAtZero: true, title: { display: true, text: `${errAxis()}. Green = selected model, dark grey = baselines` } }, y: { grid: { display: false } } },
    },
  });

  draw("c-rmse", {
    type: "line",
    data: {
      labels: H.map((h) => `${h} h`),
      datasets: [
        line(label(mk), by(m, mk, errKey()), COLORS.selected, { pointRadius: 4, borderWidth: 3, tension: 0 }),
        ...BASELINES.map((b) => line(BASE_LABELS[b], by(m, b, errKey()), COLORS[b], { pointRadius: 4, tension: 0 })),
        line(BASE_LABELS.oracle_weather, by(m, "oracle_weather", errKey()), COLORS.oracle_weather, { pointRadius: 4, borderDash: [6, 4], tension: 0 }),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: errTip } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: errAxis() } }, x: { grid: { display: false } } },
    },
  });

  const skillBars = (labels, getter) => ({
    type: "bar",
    data: {
      labels,
      datasets: BASELINES.map((b) => ({
        label: `vs ${BASE_LABELS[b]}`, data: getter(b).map((v) => (v == null ? null : v * 100)), backgroundColor: COLORS[b],
        borderRadius: 4, borderSkipped: "start", categoryPercentage: 0.75, barPercentage: 0.9,
      })),
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(0)}% ${c.raw >= 0 ? "lower" : "higher"} error` } } },
      scales: { y: { title: { display: true, text: "% lower error than baseline (skill x 100)" } }, x: { grid: { display: false } } },
    },
  });
  draw("c-skill", skillBars(H.map((h) => `${h} h`), (b) => by(m, mk, `skill_vs_${b}`)));
  draw("c-city", skillBars(cities, (b) => byCity.map((rows) => get(rows, mk, hz, `skill_vs_${b}`))));

  const scl = (r, k) => (pctMode() && r.ghi_mean ? (100 * r[k]) / r.ghi_mean : r[k]);
  const breakdown = (id, rows, key, fmt, axis) => draw(id, {
    type: "line",
    data: {
      labels: rows.map((r) => fmt(r[key])),
      datasets: [
        line(label(mk), rows.map((r) => scl(r, mk)), COLORS.selected, { pointRadius: 3, borderWidth: 2.5, tension: 0.2 }),
        ...BASELINES.map((b) => line(BASE_LABELS[b], rows.map((r) => scl(r, b)), COLORS[b], { pointRadius: 3, borderWidth: 1.5, tension: 0.2 })),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: errTip } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: errAxis() } }, x: { grid: { display: false }, title: { display: !!axis, text: axis } } },
    },
  });
  breakdown("c-month", byMonth, "month", (v) => MONTHS[v - 1]);
  breakdown("c-hour", byHour, "hour", (v) => `${String(v).padStart(2, "0")}:30`, "Hour ending (IST)");

  $("imp-note").hidden = imp.length > 0;
  $("c-imp").parentElement.hidden = imp.length === 0;
  if (imp.length) {
    draw("c-imp", {
      type: "bar",
      data: {
        labels: imp.map((i) => i.feature),
        datasets: [{ label: "Share", data: imp.map((i) => i.importance * 100), backgroundColor: COLORS.selected, borderRadius: 4, borderSkipped: "start" }],
      },
      options: {
        indexAxis: "y",
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.toFixed(1)}% of the importance` } } },
        scales: { x: { title: { display: true, text: "% of total permutation importance" } }, y: { grid: { display: false } } },
      },
    });
  } else if (charts["c-imp"]) { charts["c-imp"].destroy(); delete charts["c-imp"]; }

  const top = Math.ceil(Math.max(...sc.map((p) => Math.max(p.x, p.y)), 100) / 100) * 100;
  draw("c-scatter", {
    type: "scatter",
    data: {
      datasets: [
        { label: label(mk), data: sc, backgroundColor: "rgba(26,127,55,0.35)", borderColor: "rgba(26,127,55,0.35)", pointRadius: 2.5, pointHoverRadius: 5 },
        { label: "Perfect forecast", type: "line", data: [{ x: 0, y: 0 }, { x: top, y: top }], borderColor: "#474747", backgroundColor: "#474747", borderWidth: 1, borderDash: [4, 4], pointRadius: 0 },
      ],
    },
    options: {
      plugins: { tooltip: { callbacks: { label: (c) => `actual ${Math.round(c.raw.x)}, forecast ${Math.round(c.raw.y)} W/m2` } } },
      scales: {
        x: { type: "linear", min: 0, max: top, title: { display: true, text: "Actual GHI (W/m2)" } },
        y: { min: 0, max: top, title: { display: true, text: "Forecast GHI (W/m2)" } },
      },
    },
  });

  const fmt = (v, d = 1) => (v == null ? "" : v.toFixed(d));
  // One horizon only (the one selected), errors in the chosen unit, skill as % lower error
  const sk = (v) => `<td class="${v >= 0 ? "pos" : "neg"}">${pctBetter(v)}</td>`;
  const order = [mk, ...BASELINES, "oracle_weather"];
  const meanGhi = (r) => (100 * r.RMSE) / r.nRMSE_pct;               // average daytime GHI of the scored hours
  const errCells = (r) => pctMode()
    ? `<td>${fmt(r.nRMSE_pct)}</td><td>${fmt((100 * r.MAE) / meanGhi(r))}</td>`
    : `<td>${fmt(r.RMSE)}</td><td>${fmt(r.MAE)}</td><td>${fmt(r.nRMSE_pct)}</td>`;
  const errHead = pctMode()
    ? "<th>RMSE (% of avg GHI)</th><th>MAE (% of avg GHI)</th>"
    : "<th>RMSE (W/m2)</th><th>MAE (W/m2)</th><th>RMSE as % of avg GHI</th>";
  $("tbl-metrics").innerHTML =
    `<thead><tr><th>Model (${hz} h ahead)</th>${errHead}<th>R2</th>` +
    "<th>Lower error than climatology</th><th>than persistence</th><th>than smart persistence</th></tr></thead><tbody>" +
    m.filter((r) => order.includes(r.model) && r.horizon === hz)
      .sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model))
      .map((r) => `<tr class="${r.model === mk ? "sel" : ""}"><td>${label(r.model)}</td>` +
        `${errCells(r)}<td>${fmt(r.R2, 3)}</td>` +
        `${sk(r.skill_vs_climatology)}${sk(r.skill_vs_persistence)}${sk(r.skill_vs_smart_persistence)}</tr>`).join("") +
    "</tbody>";

  const all = [...ML, ...BASELINES, "oracle_weather"];
  $("tbl-compare").innerHTML =
    `<thead><tr><th>Model</th>${H.map((h) => `<th>${h} h</th>`).join("")}</tr></thead><tbody>` +
    all.map((x) => `<tr class="${x === mk ? "sel" : ""}"><td>${label(x)}</td>` +
      H.map((h) => {
        const v = get(m, x, h, errKey());
        const best = Math.min(...ML.map((y) => get(m, y, h, errKey())));
        return `<td>${v === best ? `<b>${fmt(v)}</b>` : fmt(v)}</td>`;
      }).join("") + "</tr>").join("") + "</tbody>";

  $("dl-metrics").href = `/api/download/metrics.csv?${qs({ model: mk, city })}`;
  $("dl-comparison").href = `/api/download/comparison.csv?${qs({ city })}`;
  $("dl-preds").href = `/api/download/predictions.csv?${qs({ model: mk, city: city || "Delhi", horizon: hz })}`;
  $("dl-preds").title = city ? "" : "In the all-cities view this file is for Delhi. Pick a city for another.";
}

// ------------------------------------------------------------- report download
const REPORT_CHARTS = [
  ["c-compare", "All models compared"], ["c-rmse", "Selected model vs baselines, by horizon"],
  ["c-skill", "Skill score by horizon"], ["c-city", "Skill score by city"],
  ["c-month", "Error by month"], ["c-hour", "Error by hour of day"],
  ["c-imp", "Permutation importance"], ["c-scatter", "Predicted vs actual"],
];

function reportHtml() {
  const scope = state.city === "all" ? "all 5 cities" : state.city;
  const when = new Date().toLocaleString("en-IN", { timeZone: "Asia/Kolkata" });
  const imgs = REPORT_CHARTS.filter(([id]) => charts[id])
    .map(([id, t]) => `<figure><figcaption>${t}</figcaption><img src="${charts[id].toBase64Image("image/png", 1)}"></figure>`).join("");
  const tiles = [...$("eval-tiles").querySelectorAll(".tile")]
    .map((t) => `<div class="tile"><div class="k">${t.children[0].textContent}</div><div class="v">${t.children[1].innerHTML}</div></div>`).join("");
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Solar forecast analysis: ${label(state.model)}, ${scope}</title>
<style>
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;max-width:960px;margin:24px auto;padding:0 20px;line-height:1.5}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px} .sub{color:#666;margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.tile{border:1px solid #ddd;border-radius:8px;padding:10px}
.k{font-size:12px;color:#666}.v{font-size:20px;font-weight:600}.v small{font-size:12px;color:#666;font-weight:400}
figure{margin:18px 0;page-break-inside:avoid}figcaption{font-weight:600;font-size:14px;margin-bottom:6px}img{width:100%;border:1px solid #eee;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:4px 8px;border-bottom:1px solid #e7e7e7}th:first-child,td:first-child{text-align:left}
tr.sel td{font-weight:600;background:#fff6cc}.pos{color:#006c10}.neg{color:#c0392b}.note{color:#666;font-size:13px}
</style></head><body>
<h1>Solar irradiance forecast analysis</h1>
<p class="sub">Model: <b>${label(state.model)}</b> &middot; Scope: ${scope} &middot; Headline horizon: ${state.horizon} h &middot; Generated ${when} IST</p>
<div class="tiles">${tiles}</div>
<h2>Method</h2>
<p class="note">Hourly global horizontal irradiance (GHI) for Delhi, Jaipur, Kolkata, Chennai and Bangalore from ERA5 reanalysis, 2025. Each model predicts the clear-sky index from information available at the time the forecast is made, one model per horizon (1, 6, 12, 24, 48 h), trained on all cities together. Testing is leave-one-month-out with a 3 day gap, scored on daytime hours (clear-sky GHI at least 50 W/m2). Skill = 1 minus RMSE(model) / RMSE(baseline). The oracle weather model is given the true weather at the target hour and is an upper bound, standing in for a perfect numerical weather forecast such as ECMWF IFS.</p>
<h2>Charts</h2>${imgs}
<h2>Metrics: ${label(state.model)} and baselines</h2>${$("tbl-metrics").outerHTML}
<h2>RMSE of every model (W/m2)</h2>${$("tbl-compare").outerHTML}
<p class="note">Lowest machine learning RMSE at each horizon in bold.</p>
</body></html>`;
}

function downloadReport() {
  const blob = new Blob([reportHtml()], { type: "text/html" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `solar_forecast_report_${state.model}_${state.city}_${state.horizon}h.html`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function printReport() {
  const w = window.open("", "_blank");
  if (!w) { alert("Allow pop-ups for this site to save the report as PDF, or use Report (HTML)."); return; }
  w.document.write(reportHtml());
  w.document.close();
  let printed = false;
  const go = () => { if (!printed) { printed = true; w.focus(); w.print(); } };
  w.onload = go;
  setTimeout(go, 800);
}

// ------------------------------------------------------------- explore tab
async function loadExplore() {
  const [raw, daily] = await Promise.all([
    api(`/api/history?${qs({ city: state.city, horizon: state.horizon, model: state.model, start: state.start, days: 7 })}`),
    api(`/api/daily?${qs({ city: state.city, horizon: state.horizon, model: state.model })}`),
  ]);
  // Only daytime hours are scored: insert an empty slot at night so lines break between days.
  const h = [];
  raw.forEach((r, i) => {
    if (i && Date.parse(r.target_time) - Date.parse(raw[i - 1].target_time) > 3600e3)
      h.push({ target_time_ist: "", gap: true });
    h.push(r);
  });
  const col = (k) => h.map((r) => (r.gap ? null : r[k]));
  draw("c-hist", {
    type: "line",
    data: {
      labels: h.map((r) => (r.gap ? "" : shortTime(r.target_time_ist))),
      datasets: [
        line("Actual (ERA5)", col("ghi_tgt"), COLORS.actual, { borderWidth: 2.5 }),
        line("10%", col("q10"), "transparent", { pointHoverRadius: 0 }),
        line("10 to 90% band", col("q90"), "transparent", { fill: "-1", backgroundColor: COLORS.band, pointHoverRadius: 0 }),
        line(label(state.model), col("pred"), COLORS.selected),
        line("Climatology", col("pred_climatology"), COLORS.climatology, { borderWidth: 1.5 }),
        line("Smart persistence", col("pred_smart_persistence"), COLORS.smart_persistence, { borderWidth: 1.5 }),
        line("Oracle weather", col("pred_oracle_weather"), COLORS.oracle_weather, { borderWidth: 1.5, borderDash: [5, 4], hidden: true }),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: {
        legend: { labels: { filter: (i) => i.text !== "10%" } },
        tooltip: { filter: (i) => i.dataset.label !== "10%" && i.raw != null, callbacks: { label: wm2 } },
      },
      scales: {
        x: { ticks: { autoSkip: false, maxRotation: 0,
               callback(v) { return h[v].gap && h[v + 1] ? shortTime(h[v + 1].target_time_ist).slice(0, 6) : (v === 0 && h[0] ? shortTime(h[0].target_time_ist).slice(0, 6) : null); } },
             grid: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: `GHI (W/m2), ${state.horizon} h ahead, daytime hours` } },
      },
    },
  });

  draw("c-daily", {
    type: "line",
    data: {
      labels: daily.map((r) => r.date),
      datasets: [
        line("Actual (ERA5)", daily.map((r) => r.ghi_tgt), COLORS.actual, { borderWidth: 1.5 }),
        line(label(state.model), daily.map((r) => r.pred), COLORS.selected, { borderWidth: 1.5 }),
        line("Climatology", daily.map((r) => r.pred_climatology), COLORS.climatology, { borderWidth: 1.5, hidden: true }),
      ],
    },
    options: {
      interaction: hoverOpts,
      onClick: (_e, els) => {
        if (!els.length) return;
        const d = daily[els[0].index].date;
        state.start = d > "2025-12-24" ? "2025-12-24" : d;
        $("start").value = state.start;
        loadExplore();
      },
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(2)} kWh/m2` } } },
      scales: {
        x: { ticks: { maxTicksLimit: 12, maxRotation: 0, callback(v) { const s = this.getLabelForValue(v); return MONTHS[+s.slice(5, 7) - 1]; } }, grid: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: "kWh/m2 per day" } },
      },
    },
  });
}

// ------------------------------------------------------------- external comparison
const EXT_COLORS = {
  nwp_ifs: "#6a4ce2", nwp_icon: "#9c88f0", nwp_gfs: "#c9bff7",
  lightgbm: "#00a3a3", hybrid_ifs: "#23964a", hybrid_all: "#0f3d24", climatology: "#f2a600",
  pvlib_true_cloud: "#f2a600", ml_true_cloud: "#1a7f37", pvlib_ifs_cloud: "#e8590c", ml_ifs_cloud: "#23964a",
};

async function loadExternal() {
  const city = scopeCity();
  const { meta: em, rows } = await api(`/api/external?${qs({ city })}`);
  const H = meta.horizons;
  const L = (k) => em.labels[k] || k;
  const get = (k, h, key = errKey()) => rows.find((r) => r.model === k && r.horizon === h)?.[key];
  const has = (k) => rows.some((r) => r.model === k);
  const best = has("hybrid_all") ? "hybrid_all" : "hybrid_ifs";

  $("ext-intro").innerHTML =
    `Three outside references, scored on the same daytime hours of 2025 as our models (leave-one-month-out, ERA5 as truth). ` +
    `<b>1. Same-input method:</b> pvlib, the standard open-source solar library, turns cloud cover and sun position into GHI; our model gets exactly the same columns. ` +
    `<b>2. Raw weather models:</b> archived operational forecasts from ${em.nwp.join(", ")}, taken from the Open-Meteo archive of past runs. ` +
    `<b>3. Hybrid:</b> our usual inputs plus the weather-model forecasts, so the machine learning corrects their errors for each city. ` +
    `Our extra: one forecast every hour for 1, 6, 12, 24 and 48 h ahead.`;

  const hz = state.horizon;
  const sk = (k, h) => 1 - get(k, h, "RMSE") / get("nwp_ifs", h, "RMSE");
  const u = pctMode() ? "%" : "W/m2";
  $("ext-tiles").innerHTML = [
    ["Best hybrid RMSE", `${get(best, hz).toFixed(1)} <small>${u}</small>`],
    ["Raw ECMWF IFS RMSE", `${get("nwp_ifs", hz).toFixed(1)} <small>${u}</small>`],
    ["Hybrid vs IFS", `${pctBetter(sk(best, hz))} <small>lower error</small>`],
    ["Same input: ours vs pvlib", `${get("ml_ifs_cloud", hz).toFixed(0)} <small>vs ${get("pvlib_ifs_cloud", hz).toFixed(0)} ${u}</small>`],
  ].map(([k, v]) => `<div class="tile"><div class="tile-label">${k}, ${hz} h</div><div class="tile-value">${v}</div></div>`).join("");

  const headKeys = ["nwp_ifs", "nwp_icon", "nwp_gfs", "climatology", "lightgbm", "hybrid_ifs", "hybrid_all"].filter(has);
  draw("c-ext", {
    type: "line",
    data: {
      labels: H.map((h) => `${h} h`),
      datasets: headKeys.map((k) => line(L(k), H.map((h) => get(k, h)), EXT_COLORS[k], {
        borderWidth: k.startsWith("hybrid") ? 3 : 2, borderDash: k.startsWith("nwp_") ? [6, 4] : [], pointRadius: 3,
      })),
    },
    options: { interaction: hoverOpts, plugins: { tooltip: { callbacks: { label: errTip } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: errAxis() } } } },
  });

  const sameKeys = ["pvlib_true_cloud", "ml_true_cloud", "pvlib_ifs_cloud", "ml_ifs_cloud"].filter(has);
  draw("c-same", {
    type: "bar",
    data: { labels: H.map((h) => `${h} h`),
      datasets: sameKeys.map((k) => ({ label: L(k), data: H.map((h) => get(k, h)), backgroundColor: EXT_COLORS[k], borderRadius: 4 })) },
    options: { plugins: { tooltip: { callbacks: { label: errTip } } }, scales: { y: { beginAtZero: true, title: { display: true, text: errAxis() } } } },
  });

  const skillKeys = ["lightgbm", "nwp_icon", "ml_ifs_cloud", "hybrid_ifs", "hybrid_all"].filter(has);
  draw("c-ext-skill", {
    type: "bar",
    data: { labels: H.map((h) => `${h} h`),
      datasets: skillKeys.map((k) => ({ label: L(k), data: H.map((h) => sk(k, h) * 100), backgroundColor: EXT_COLORS[k], borderRadius: 4 })) },
    options: { plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${Math.abs(c.raw).toFixed(0)}% ${c.raw >= 0 ? "lower" : "higher"} error than IFS` } } },
      scales: { y: { title: { display: true, text: "% lower error than ECMWF IFS" } } } },
  });

  const fmt = (v, d = 1) => (v == null ? "" : v.toFixed(d));
  const order = ["hybrid_all", "hybrid_ifs", "nwp_ifs", "nwp_icon", "nwp_gfs", "lightgbm",
    "ml_ifs_cloud", "pvlib_ifs_cloud", "ml_true_cloud", "pvlib_true_cloud", "climatology", "smart_persistence"].filter(has);
  $("tbl-ext").innerHTML =
    `<thead><tr><th>Method</th>${H.map((h) => `<th>${h} h</th>`).join("")}</tr></thead><tbody>` +
    order.map((k) => `<tr class="${k === best ? "sel" : ""}"><td>${L(k)}</td>` + H.map((h) => {
      const v = get(k, h), s = sk(k, h);
      const lo = Math.min(...order.filter((x) => !x.includes("true_cloud")).map((x) => get(x, h)));
      const cell = v === lo ? `<b>${fmt(v)}</b>` : fmt(v);
      return `<td>${cell} <span class="${s >= 0 ? "pos" : "neg"}">(${s >= 0 ? "" : "-"}${Math.abs(Math.round(s * 100))}%)</span></td>`;
    }).join("") + "</tr>").join("") + "</tbody>";
  $("dl-external").href = `/api/download/external.csv?${qs({ city })}`;
}

// ------------------------------------------------------------- wiring
function refresh() {
  fillNames();
  const run = { live: loadLive, eval: loadEval, external: loadExternal, explore: loadExplore, about: async () => {}, why: async () => {} }[state.tab];
  run().catch((e) => console.error(e));
}

function setTab(tab) {
  state.tab = tab;
  // "All 5 cities" only makes sense on the evaluation tab
  const allOpt = $("city").querySelector('option[value="all"]');
  const multi = tab === "eval" || tab === "external";
  allOpt.hidden = !multi;
  allOpt.disabled = !multi;
  if (!multi && state.city === "all") { state.city = "Delhi"; $("city").value = "Delhi"; }
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  document.querySelectorAll(".only-eval, .only-explore").forEach((el) => {
    el.style.display = ((tab === "eval" || tab === "external") && el.classList.contains("only-eval")) ||
                       (tab === "explore" && el.classList.contains("only-explore")) ? "" : "none";
  });
  $("model").parentElement.style.display = tab === "external" ? "none" : "";
  const info = tab === "about" || tab === "why";
  $("city").parentElement.parentElement.style.display = info ? "none" : "";
  const [eyebrow, title] = SECTION_TITLES[tab];
  $("sec-eyebrow").textContent = eyebrow;
  $("sec-title").textContent = title;
  refresh();
}

const SECTION_TITLES = {
  live: ["Live forecast", "The next 48 hours of sunshine."],
  eval: ["Model evaluation", "How good is each model?"],
  external: ["Outside comparison", "Same inputs, real weather models."],
  explore: ["Explore 2025", "Every hour of a full year, tested."],
  why: ["Why it matters", "Sunshine you can plan around."],
  about: ["How it works", "From sun angle to forecast."],
};

// Switch tab from the nav and bring the dashboard into view.
function goTab(tab, target) {
  setTab(tab);
  const el = target ? $(target) : $("app");
  window.scrollTo({ top: el.getBoundingClientRect().top + window.scrollY - 80, behavior: "smooth" });
}

async function init() {
  meta = await api("/api/meta");
  $("model").innerHTML = Object.entries(meta.models).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("");
  $("city").innerHTML = `<option value="all">All 5 cities</option>` +
    Object.keys(meta.cities).map((c) => `<option>${c}</option>`).join("");
  $("horizon").innerHTML = meta.horizons.map((h) => `<option value="${h}">${h} h ahead</option>`).join("");
  $("model").value = state.model;
  $("city").value = state.city;
  $("horizon").value = state.horizon;
  $("meta-line").textContent = `Models trained ${meta.trained_at.slice(0, 10)} on ${meta.data_period}. ` +
    `${meta.n_scored.toLocaleString()} out-of-sample forecasts scored per model.`;
  $("model").onchange = (e) => { state.model = e.target.value; refresh(); };
  $("city").onchange = (e) => { state.city = e.target.value; refresh(); };
  $("horizon").onchange = (e) => { state.horizon = +e.target.value; refresh(); };
  $("unit").onchange = (e) => { state.unit = e.target.value; refresh(); };
  $("start").onchange = (e) => { if (e.target.value) { state.start = e.target.value; refresh(); } };
  $("dl-report").onclick = downloadReport;
  $("dl-pdf").onclick = printReport;
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => goTab(b.dataset.tab)));
  document.querySelectorAll("[data-go]").forEach((b) => (b.onclick = (e) => { e.preventDefault(); goTab(b.dataset.go, b.dataset.target); }));
  setTab("live");
  api("/api/metrics").then((m) => {
    const r = (x) => m.find((row) => row.model === x && row.horizon === 6).RMSE;
    const best = Math.min(...BASELINES.map(r));
    $("hero-skill").textContent = `${Math.round((1 - r("lightgbm") / best) * 100)}%`;
  }).catch(() => {});
}

init();
