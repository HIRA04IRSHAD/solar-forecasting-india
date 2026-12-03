// Solar forecasting dashboard. Plain JS + Chart.js, talks to the FastAPI backend.
const COLORS = {
  actual: "#191919",
  lightgbm: "#257de0",
  climatology: "#f47230",
  smart_persistence: "#00b894",
  persistence: "#f2a600",
  oracle_weather: "#6a4ce2",
  ifs: "#6a4ce2",
  clear_sky: "#b5b5b5",
  band: "rgba(37,125,224,0.16)",
};
const LABELS = {
  climatology: "Climatology",
  persistence: "Persistence",
  smart_persistence: "Smart persistence",
  lightgbm: "LightGBM (ours)",
  oracle_weather: "Oracle weather (IFS stand-in)",
};
const MODELS = ["climatology", "persistence", "smart_persistence", "lightgbm", "oracle_weather"];

Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
Chart.defaults.color = "#666666";
Chart.defaults.borderColor = "#e7e7e7";
Chart.defaults.plugins.legend.labels.boxWidth = 14;
Chart.defaults.plugins.legend.labels.boxHeight = 3;
Chart.defaults.plugins.tooltip.backgroundColor = "#191919";
Chart.defaults.elements.point.radius = 0;
Chart.defaults.elements.point.hoverRadius = 4;
Chart.defaults.elements.line.borderWidth = 2;
Chart.defaults.maintainAspectRatio = false;

const $ = (id) => document.getElementById(id);
const state = { tab: "live", city: "Delhi", horizon: 24, start: "2025-06-01" };
const charts = {};
let meta = null;

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

function draw(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($(id), config);
  return charts[id];
}

const line = (label, data, color, extra = {}) =>
  ({ label, data, borderColor: color, backgroundColor: color, tension: 0.25, spanGaps: false, ...extra });

const hoverOpts = { mode: "index", intersect: false };

// Vertical marker at a category index (the "now" line on the live chart).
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

// Format an IST timestamp "YYYY-MM-DD HH:MM" as "03 Dec 14:00".
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
function shortTime(s) {
  const [d, t] = s.split(/[ T]/);
  const [, m, day] = d.split("-");
  return `${day} ${MONTHS[+m - 1]} ${t.slice(0, 5)}`;
}

// ------------------------------------------------------------- live tab
// The browser fetches live weather from Open-Meteo itself (free, no key) and sends it to
// the API, which runs the model. Shared cloud servers get rate-limited by Open-Meteo, so
// the server only fetches on its own as a fallback.
const OM = "https://api.open-meteo.com/v1/forecast";
const OM_VARS = "shortwave_radiation,cloud_cover,precipitation,temperature_2m,dew_point_2m," +
                "wind_speed_10m,wind_direction_10m,surface_pressure";
async function liveForecast(city) {
  const [lat, lon] = meta.cities[city];
  const base = `${OM}?latitude=${lat}&longitude=${lon}&timezone=GMT&wind_speed_unit=ms`;
  try {
    const [w, ifs] = await Promise.all([
      fetch(`${base}&hourly=${OM_VARS}&past_days=4&forecast_days=3`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch(`${base}&hourly=shortwave_radiation&forecast_days=3&models=ecmwf_ifs025`).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    const r = await fetch("/api/live", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city, hourly: w.hourly, ifs_hourly: ifs ? ifs.hourly : null }),
    });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  } catch (e) {
    console.warn("browser weather fetch failed, asking the server instead", e);
    return api(`/api/live?city=${city}`);
  }
}

async function loadLive() {
  $("live-status").textContent = "Fetching live weather and running the model...";
  let d;
  try {
    d = await liveForecast(state.city);
  } catch (e) {
    $("live-status").textContent = `Live forecast unavailable: ${e.message}`;
    return;
  }
  $("t-issue").textContent = shortTime(d.issue_time_ist);
  $("t-energy").textContent = d.next24_kwh.toFixed(2);
  $("t-cloud").textContent = Math.round(d.now.cloud_pct);
  $("t-temp").textContent = `${d.now.temp_c} C / ${d.now.rh}%`;

  const obs = d.observed, fc = d.forecast;
  const labels = [...obs.map((o) => o.time_ist), ...fc.map((f) => f.time_ist)].map(shortTime);
  const pad = (arr) => [...obs.map(() => null), ...arr];
  // connect the observed line to the first forecast point
  const lastObs = obs.length ? obs[obs.length - 1].ghi : null;
  const joinPad = (arr) => [...obs.map((_, i) => (i === obs.length - 1 ? lastObs : null)), ...arr];
  draw("c-live", {
    type: "line",
    data: {
      labels,
      datasets: [
        line("Observed", [...obs.map((o) => o.ghi), ...fc.map(() => null)], COLORS.actual),
        line("Clear sky", [...obs.map((o) => o.clear_sky), ...fc.map((f) => f.clear_sky)], COLORS.clear_sky, { borderDash: [5, 4], borderWidth: 1.5 }),
        line("10%", pad(fc.map((f) => f.q10)), "transparent", { pointHoverRadius: 0 }),
        line("10 to 90% band", pad(fc.map((f) => f.q90)), "transparent", { fill: "-1", backgroundColor: COLORS.band, pointHoverRadius: 0 }),
        line("LightGBM (ours)", joinPad(fc.map((f) => f.lightgbm)), COLORS.lightgbm, { borderWidth: 2.5 }),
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
        tooltip: { filter: (i) => i.dataset.label !== "10%" && i.raw != null,
                   callbacks: { label: (c) => `${c.dataset.label}: ${Math.round(c.raw)} W/m2` } },
      },
      scales: {
        x: { ticks: { maxTicksLimit: 12, maxRotation: 0 }, grid: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: "GHI (W/m2)" } },
      },
    },
    plugins: [nowLine],
  });
  $("live-status").textContent =
    `Inputs: ${d.source}. Lead times 2 to 48 h use the model trained for the next horizon up (1, 6, 12, 24, 48 h). Refreshed every 15 minutes.`;

  const rows = fc.filter((f) => f.clear_sky >= 50);
  $("tbl-live").innerHTML =
    "<thead><tr><th>Time (IST)</th><th>Lead (h)</th><th>LightGBM</th><th>10 to 90%</th><th>ECMWF IFS</th><th>Climatology</th><th>Clear sky</th></tr></thead><tbody>" +
    rows.map((f) => `<tr><td>${shortTime(f.time_ist)}</td><td>${f.lead}</td><td>${Math.round(f.lightgbm)}</td>` +
      `<td>${Math.round(f.q10)} to ${Math.round(f.q90)}</td><td>${f.ifs == null ? "n/a" : Math.round(f.ifs)}</td>` +
      `<td>${f.climatology == null ? "n/a" : Math.round(f.climatology)}</td><td>${Math.round(f.clear_sky)}</td></tr>`).join("") +
    "</tbody>";
}

// ------------------------------------------------------------- evaluation tab
async function loadEval() {
  const [m, imp] = await Promise.all([
    api(`/api/metrics?city=${state.city}`),
    api(`/api/importance?horizon=${state.horizon}&top=12`),
  ]);
  $("eval-scope").textContent = `(${state.city})`;
  const H = meta.horizons;
  const by = (rows, model, key) => H.map((h) => rows.find((r) => r.model === model && r.horizon === h)?.[key]);

  draw("c-rmse", {
    type: "line",
    data: {
      labels: H.map((h) => `${h} h`),
      datasets: MODELS.map((mo) => line(LABELS[mo], by(m, mo, "RMSE"), COLORS[mo], {
        pointRadius: 4, borderWidth: mo === "lightgbm" ? 3 : 2,
        borderDash: mo === "oracle_weather" ? [6, 4] : [], tension: 0 })),
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(1)} W/m2` } } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "RMSE (W/m2)" } }, x: { grid: { display: false } } },
    },
  });

  const base = ["climatology", "persistence", "smart_persistence"];
  draw("c-skill", {
    type: "bar",
    data: {
      labels: H.map((h) => `${h} h`),
      datasets: base.map((b) => ({
        label: `vs ${LABELS[b]}`, data: by(m, "lightgbm", `skill_vs_${b}`),
        backgroundColor: COLORS[b], borderRadius: 4, borderSkipped: "start", categoryPercentage: 0.75, barPercentage: 0.9,
      })),
    },
    options: {
      interaction: hoverOpts,
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(2)}` } } },
      scales: { y: { title: { display: true, text: "Skill score" } }, x: { grid: { display: false } } },
    },
  });

  draw("c-imp", {
    type: "bar",
    data: {
      labels: imp.map((i) => i.feature),
      datasets: [{ label: "Share of gain", data: imp.map((i) => i.importance * 100),
                   backgroundColor: COLORS.lightgbm, borderRadius: 4, borderSkipped: "start" }],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.toFixed(1)}% of gain` } } },
      scales: { x: { title: { display: true, text: `% of gain, ${state.horizon} h horizon` } }, y: { grid: { display: false } } },
    },
  });

  const fmt = (v, d = 1) => (v == null ? "" : v.toFixed(d));
  const sk = (v) => `<td class="${v >= 0 ? "pos" : "neg"}">${fmt(v, 2)}</td>`;
  $("tbl-metrics").innerHTML =
    `<thead><tr><th>Model (${state.city})</th><th>Horizon</th><th>RMSE</th><th>MAE</th><th>nRMSE %</th><th>R2</th>` +
    "<th>Skill vs clim.</th><th>Skill vs pers.</th><th>Skill vs smart pers.</th></tr></thead><tbody>" +
    m.sort((a, b) => a.horizon - b.horizon || MODELS.indexOf(a.model) - MODELS.indexOf(b.model))
      .map((r) => `<tr class="${r.model === "lightgbm" ? "ours" : ""}"><td>${LABELS[r.model]}</td><td>${r.horizon} h</td>` +
        `<td>${fmt(r.RMSE)}</td><td>${fmt(r.MAE)}</td><td>${fmt(r.nRMSE_pct)}</td><td>${fmt(r.R2, 3)}</td>` +
        `${sk(r.skill_vs_climatology)}${sk(r.skill_vs_persistence)}${sk(r.skill_vs_smart_persistence)}</tr>`).join("") +
    "</tbody>";
}

// ------------------------------------------------------------- explore tab
async function loadExplore() {
  const [raw, daily] = await Promise.all([
    api(`/api/history?city=${state.city}&horizon=${state.horizon}&start=${state.start}&days=7`),
    api(`/api/daily?city=${state.city}&horizon=${state.horizon}`),
  ]);
  // Only daytime hours are scored: insert an empty slot at night so lines break between days.
  const h = [];
  raw.forEach((r, i) => {
    if (i && Date.parse(r.target_time) - Date.parse(raw[i - 1].target_time) > 3600e3)
      h.push({ target_time_ist: "", gap: true });
    h.push(r);
  });
  draw("c-hist", {
    type: "line",
    data: {
      labels: h.map((r) => (r.gap ? "" : shortTime(r.target_time_ist))),
      datasets: [
        line("Actual (ERA5)", h.map((r) => r.ghi_tgt), COLORS.actual, { borderWidth: 2.5 }),
        line("10%", h.map((r) => r.q10), "transparent", { pointHoverRadius: 0 }),
        line("10 to 90% band", h.map((r) => r.q90), "transparent", { fill: "-1", backgroundColor: COLORS.band, pointHoverRadius: 0 }),
        line("LightGBM (ours)", h.map((r) => r.pred_lightgbm), COLORS.lightgbm),
        line("Climatology", h.map((r) => r.pred_climatology), COLORS.climatology, { borderWidth: 1.5 }),
        line("Smart persistence", h.map((r) => r.pred_smart_persistence), COLORS.smart_persistence, { borderWidth: 1.5 }),
        line("Oracle weather", h.map((r) => r.pred_oracle_weather), COLORS.oracle_weather, { borderWidth: 1.5, borderDash: [5, 4], hidden: true }),
      ],
    },
    options: {
      interaction: hoverOpts,
      plugins: {
        legend: { labels: { filter: (i) => i.text !== "10%" } },
        tooltip: { filter: (i) => i.dataset.label !== "10%",
                   callbacks: { label: (c) => `${c.dataset.label}: ${Math.round(c.raw)} W/m2` } },
      },
      scales: {
        x: { ticks: { autoSkip: false, maxRotation: 0,
               callback(v) { return h[v].gap && h[v + 1] ? h[v + 1].target_time_ist && shortTime(h[v + 1].target_time_ist).slice(0, 6) : (v === 0 ? shortTime(h[0].target_time_ist).slice(0, 6) : null); } },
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
        line("LightGBM (ours)", daily.map((r) => r.pred_lightgbm), COLORS.lightgbm, { borderWidth: 1.5 }),
        line("Climatology", daily.map((r) => r.pred_climatology), COLORS.climatology, { borderWidth: 1.5, hidden: true }),
      ],
    },
    options: {
      interaction: hoverOpts,
      onClick: (_e, els) => {
        if (!els.length) return;
        const d = daily[els[0].index].date;
        const max = "2025-12-24";
        state.start = d > max ? max : d;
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

// ------------------------------------------------------------- wiring
function refresh() {
  const run = { live: loadLive, eval: loadEval, explore: loadExplore, about: async () => {} }[state.tab];
  run().catch((e) => console.error(e));
}

function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  document.querySelectorAll(".only-eval, .only-explore").forEach((el) => {
    el.style.display = (tab === "eval" && el.classList.contains("only-eval")) ||
                       (tab === "explore" && el.classList.contains("only-explore")) ? "" : "none";
  });
  $("city").parentElement.style.display = tab === "about" ? "none" : "";
  refresh();
}

async function init() {
  meta = await api("/api/meta");
  $("city").innerHTML = Object.keys(meta.cities).map((c) => `<option>${c}</option>`).join("");
  $("horizon").innerHTML = meta.horizons.map((h) => `<option value="${h}">${h} h ahead</option>`).join("");
  $("city").value = state.city;
  $("horizon").value = state.horizon;
  $("meta-line").textContent = `Models trained ${meta.trained_at.slice(0, 10)} on ${meta.data_period}. ` +
    `${meta.n_scored.toLocaleString()} out-of-sample forecasts scored.`;
  $("city").onchange = (e) => { state.city = e.target.value; refresh(); };
  $("horizon").onchange = (e) => { state.horizon = +e.target.value; refresh(); };
  $("start").onchange = (e) => { if (e.target.value) { state.start = e.target.value; refresh(); } };
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
  setTab("live");
}

init();
