const $ = (s) => document.querySelector(s);
const money = (v, d = 0) => "$" + Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const kg = (v) => Number(v).toLocaleString(undefined, { maximumFractionDigits: 1 }) + " kg";
const g = (v) => Math.round(v).toLocaleString();
const pct = (v, d = 1) => Number(v).toFixed(d) + "%";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

let META = null, ITEMS = [], PLAN = null, PLAN_IDX = 0, SNAP = null, WANT_SCALE = false;

// ---------- tabs ----------
document.querySelectorAll("nav button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("nav button, .tab").forEach((e) => e.classList.remove("active"));
    b.classList.add("active");
    $("#" + b.dataset.tab).classList.add("active");
    if (b.dataset.tab === "evidence") loadEvidence();
  })
);

// ---------- snap ----------
async function loadSamples() {
  const { samples } = await api("/api/samples");
  $("#samples").innerHTML = samples.map((s) =>
    `<button type="button" data-file="${esc(s.file)}" title="${esc(s.label)}"><img src="/samples/${esc(s.file)}" alt="Sample dish: ${esc(s.label)}" loading="lazy"></button>`).join("");
  document.querySelectorAll("#samples button").forEach((b) => b.addEventListener("click", async () => {
    document.querySelectorAll("#samples button").forEach((x) => x.classList.toggle("active", x === b));
    const fd = new FormData(); fd.append("file", b.dataset.file);
    await runSnap(() => api("/api/snap/sample", { method: "POST", body: fd }));
  }));
}
$("#photo-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  document.querySelectorAll("#samples button").forEach((x) => x.classList.remove("active"));
  const fd = new FormData(); fd.append("photo", file);
  await runSnap(() => api("/api/snap", { method: "POST", body: fd }));
  e.target.value = "";
});
$("#shoot-label").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#photo-input").click(); } });

async function runSnap(call) {
  $("#readout-empty").hidden = false; $("#readout-body").hidden = true;
  $("#readout-empty").innerHTML = "<p>Weighing the photo…</p>";
  try { showSnap(await call()); }
  catch (e) { $("#readout-empty").innerHTML = `<p>That didn't work.</p><p class="muted">${esc(e.message)}</p>`; }
}

function snapCost(grams) {
  const it = ITEMS.find((i) => i.id == $("#snap-item").value);
  return it ? (grams / 1000 / it.kg_per_unit) * it.unit_cost : 0;
}
function drawRange(truth) {
  const max = Math.max(SNAP.hi, truth || 0) * 1.12;
  const p = (v) => (100 * v) / max + "%";
  $("#range-fill").style.left = p(SNAP.lo); $("#range-fill").style.width = (100 * (SNAP.hi - SNAP.lo)) / max + "%";
  $("#range-est").style.left = p(SNAP.est_grams);
  $("#range-lo").textContent = g(SNAP.lo) + " g"; $("#range-hi").textContent = g(SNAP.hi) + " g";
  $("#range-truth").hidden = !truth;
  if (truth) $("#range-truth").style.left = p(truth);
}
function setScaleMode(on) {
  WANT_SCALE = on;
  $("#scale-field").hidden = !on;
  $("#scale-input").required = on;
  $("#snap-submit").textContent = on ? "Log the scale weight" : `Log ${g(SNAP.est_grams)} g from the photo`;
  $("#toggle-scale").textContent = on ? (SNAP.action === "weigh" ? "No scale here, log the photo estimate" : "Use the photo estimate") : "I weighed it too";
}
function showSnap(s) {
  SNAP = s;
  $("#readout-empty").hidden = true; $("#readout-body").hidden = false;
  $("#snap-thumb").src = `/api/snap/${s.id}/thumb`;
  $("#snap-grams").textContent = g(s.est_grams);
  $("#snap-msg").textContent = ""; $("#scale-input").value = "";
  const v = $("#verdict");
  v.className = "verdict " + s.action;
  v.innerHTML = s.action === "accept"
    ? `The photo is enough for this one.<small>Log it as about ${g(s.est_grams)} g, or weigh it if you want to check.</small>`
    : `${esc(s.message)}<small>From the photo alone it would be about ${g(s.est_grams)} g.</small>`;
  if (s.sample?.suggest_item_id) $("#snap-item").value = s.sample.suggest_item_id;
  const rd = s.reading;
  $("#reader").hidden = !rd;
  if (rd) {
    $("#reader").textContent = rd.error ? `Claude could not read this photo (${rd.error}).`
      : `Claude sees: ${rd.description} Its own guess is ${g(rd.grams)} g${rd.confident ? "" : ", and it is not confident"}.`;
    const it = ITEMS.find((i) => i.name === rd.item_name);
    if (it) $("#snap-item").value = it.id;
    if (rd.reason && rd.reason !== "unknown") $("#snap-reason").value = rd.reason;
  }
  const btn = $("#use-dataset");
  btn.hidden = !s.sample;
  if (s.sample) {
    btn.textContent = `Use the dataset's scale reading (${g(s.sample.scale_grams)} g)`;
    btn.onclick = () => { $("#scale-input").value = Math.round(s.sample.scale_grams); drawRange(s.sample.scale_grams); };
  }
  drawRange(null);
  setScaleMode(s.action === "weigh");
  updateCost();
}
function updateCost() { if (SNAP) $("#snap-cost").textContent = `about ${money(snapCost(SNAP.est_grams), 2)} of ${$("#snap-item").selectedOptions[0]?.textContent || "food"}`; }
$("#snap-item").addEventListener("change", updateCost);
$("#toggle-scale").addEventListener("click", () => setScaleMode(!WANT_SCALE));
$("#scale-input").addEventListener("input", (e) => drawRange(+e.target.value || null));
$("#snap-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = { item_id: +$("#snap-item").value, reason: $("#snap-reason").value };
  if (WANT_SCALE) body.scale_grams = +$("#scale-input").value;
  const msg = $("#snap-msg");
  try {
    $("#snap-submit").disabled = true;
    const done = await post(`/api/snap/${SNAP.id}/confirm`, body);
    msg.className = "msg";
    msg.textContent = done.source === "scale"
      ? `Logged ${g(done.final_grams)} g of ${done.item_name} from the scale. The photo said ${g(done.est_grams)} g, and BinSnap has learned from the difference.`
      : `Logged ${g(done.final_grams)} g of ${done.item_name} from the photo.`;
    $("#snap-submit").textContent = "Logged"; SNAP = null;
    await refresh();
  } catch (err) { msg.className = "msg err"; msg.textContent = err.message; $("#snap-submit").disabled = false; return; }
});

async function loadKitchen() {
  if (!META.photo_estimates) {
    $("#vision-off").hidden = false;
    $("#vision-off").textContent = "Photo estimation could not start on this server, so only manual logging is available.";
    return;
  }
  const k = await api("/api/kitchen");
  const parts = [];
  if (!k.calibrated) parts.push(`<span>Calibrating: <b>${k.scale_readings} of ${k.warmup_needed}</b> scale readings. Until then every snap is weighed.</span>`);
  else {
    parts.push(`<span>Calibrated on <b>${k.scale_readings}</b> scale readings${k.demo_readings ? ` (${k.demo_readings} pre-loaded for the demo)` : ""}</span>`);
    parts.push(`<span>Next routine spot check in <b>${k.next_spot_check_in}</b> snaps</span>`);
  }
  if (k.median_error_pct_on_checks != null) parts.push(`<span>Median photo error on ${k.checks_with_estimate} checks here: <b>${pct(k.median_error_pct_on_checks, 0)}</b></span>`);
  parts.push(`<span>Logged so far: <b>${k.logged_from_photo}</b> from photos, <b>${k.logged_from_scale}</b> from the scale</span>`);
  $("#kitchen").innerHTML = parts.join("");
  const snaps = await api("/api/snaps?limit=8");
  $("#snaplist").innerHTML = snaps.length ? snaps.map((s) => `<div class="snapcard"><img src="/api/snap/${s.id}/thumb" alt="">
    <div><b>${g(s.final_grams)} g</b> ${esc(s.item_name || "")}<br>
    <span class="pill ${s.source}">${s.source === "scale" ? "weighed" : "photo"}</span>
    <span class="muted">${s.source === "scale" ? `photo said ${g(s.est_grams)} g` : `${g(s.lo)}–${g(s.hi)} g`}</span></div></div>`).join("")
    : '<p class="muted">Nothing snapped yet.</p>';
}

// ---------- tiny SVG charts ----------
function bars(el, rows, { label, value, fmt = (v) => v, horizontal = false, color = "#16222c", wide = false }) {
  const max = Math.max(...rows.map(value), 1e-9);
  if (horizontal) {
    const h = 26, w = wide ? 1300 : 640, lw = 200;
    const svg = rows.map((r, i) => {
      const bw = ((w - lw - 70) * value(r)) / max;
      return `<text x="0" y="${i * h + 17}">${esc(label(r))}</text>
        <rect x="${lw}" y="${i * h + 5}" width="${bw}" height="16" rx="2" fill="${color}"/>
        <text x="${lw + bw + 6}" y="${i * h + 17}">${fmt(value(r))}</text>`;
    }).join("");
    el.innerHTML = `<svg viewBox="0 0 ${w} ${rows.length * h + 4}" role="img">${svg}</svg>`;
    return;
  }
  const w = 640, h = 180, pad = 22, bw = (w - pad) / rows.length;
  const svg = rows.map((r, i) => {
    const bh = ((h - pad - 10) * value(r)) / max;
    const showLabel = rows.length <= 10 || i % 7 === 0;
    return `<rect x="${pad + i * bw + 1}" y="${h - pad - bh}" width="${Math.max(bw - 2, 1)}" height="${bh}" rx="2" fill="${color}"><title>${esc(label(r))}: ${fmt(value(r))}</title></rect>
      ${showLabel ? `<text x="${pad + i * bw}" y="${h - 6}">${esc(label(r))}</text>` : ""}`;
  }).join("");
  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img"><text x="0" y="12">${fmt(max)}</text>${svg}</svg>`;
}

// ---------- ledger ----------
async function loadDashboard() {
  const [s, plan] = await Promise.all([api("/api/summary?days=28"), api("/api/plan?service_level=" + $("#sl").value)]);
  $("#range").textContent = `(${s.start} to ${s.end})`;
  $("#k-kg").textContent = kg(s.total_kg);
  $("#k-kg-wk").textContent = kg(s.per_week.kg) + " a week";
  $("#k-cost").textContent = money(s.total_cost);
  $("#k-cost-wk").textContent = money(s.per_week.cost) + " a week";
  $("#k-co2").textContent = kg(s.total_co2e_kg).replace(" kg", "");
  $("#k-save").textContent = money(plan.projected_week.cost);
  $("#k-save-sub").textContent = `${kg(plan.projected_week.kg)} of food, ${kg(plan.projected_week.co2e_kg)} CO₂e, with the prep plan`;
  bars($("#chart-daily"), s.daily, { label: (r) => r.day.slice(5), value: (r) => r.kg, fmt: (v) => v.toFixed(1) });
  bars($("#chart-reason"), s.by_reason, { label: (r) => r.label, value: (r) => r.cost, fmt: money, horizontal: true, color: "#5d6c78" });
  bars($("#chart-items"), s.by_item, { label: (r) => r.name, value: (r) => r.cost, fmt: money, horizontal: true, color: "#a8324a", wide: true });
  setPlan(plan);
}

// ---------- plan ----------
function fmtQty(q, unit) { return unit === "portion" ? `${+q}` : `${(+q).toFixed(1)} ${unit}`; }
function setPlan(plan) {
  PLAN = plan;
  $("#day-picker").innerHTML = plan.days.map((d, i) =>
    `<button data-i="${i}" class="${i === PLAN_IDX ? "active" : ""}">${d.weekday} ${d.day.slice(5)}<small>${money(d.savings_cost)}</small></button>`).join("");
  document.querySelectorAll("#day-picker button").forEach((b) => b.addEventListener("click", () => { PLAN_IDX = +b.dataset.i; setPlan(PLAN); }));
  const day = plan.days[PLAN_IDX];
  $("#plan-day").textContent = `${day.weekday} ${day.day}`;
  $("#recs-body").innerHTML = day.items.map((r) => {
    const cls = r.change < 0 ? "down" : r.change > 0 ? "up" : "";
    return `<tr>
      <td>${esc(r.name)}<span class="tag ${r.action}">${r.action}</span></td>
      <td>${fmtQty(r.usual_prep, r.unit)}</td>
      <td class="prep ${cls}">${fmtQty(r.recommended_prep, r.unit)}</td>
      <td>${fmtQty(r.waste_now, r.unit)} → ${fmtQty(r.waste_expected, r.unit)}<br><span class="muted">short on ${Math.round(r.stockout_risk * 100)}% of days</span></td>
      <td>${money(r.savings_cost)}</td>
      <td class="why">${esc(r.rationale)}</td></tr>`;
  }).join("");
  $("#plan-week").textContent = `Following this plan for the whole week avoids about ${kg(plan.projected_week.kg)} of food waste (${money(plan.projected_week.cost)}, about ${kg(plan.projected_week.co2e_kg)} CO₂e).`;
}
$("#sl").addEventListener("input", (e) => ($("#sl-val").textContent = Math.round(e.target.value * 100) + "%"));
$("#sl").addEventListener("change", loadDashboard);

// ---------- evidence ----------
let EVIDENCE_DONE = false;
async function loadEvidence() {
  if (EVIDENCE_DONE) return;
  let r;
  try { r = await api("/api/evidence"); } catch (e) { $("#evidence-body").innerHTML = `<p class="muted">${esc(e.message)}</p>`; return; }
  EVIDENCE_DONE = true;
  $("#ev-n").textContent = r.same_kitchen_test.photo.n + r.unseen_kitchen.photo.n;
  const panel = (title, sub, d) => {
    const p = d.photo, b = d.baseline, max = b.mae_pct_of_mean;
    return `<div class="card ev"><h3>${title}</h3><p class="muted">${sub}</p>
      <div class="big">${pct(p.mae_pct_of_mean)}<small>average error: ${g(p.mae_g)} g on dishes averaging ${g(p.mean_true_g)} g</small></div>
      <p class="muted">95% confidence interval ${pct(p.mae_pct_of_mean_ci[0])} to ${pct(p.mae_pct_of_mean_ci[1])}, from ${p.n} dishes.</p>
      <div class="cmp">
        <span>Always guess the usual</span><span class="bar"><i style="width:100%"></i></span><span>${pct(b.mae_pct_of_mean)}</span>
        <span>BinSnap photo</span><span class="bar"><i class="us" style="width:${(100 * p.mae_pct_of_mean) / max}%"></i></span><span>${pct(p.mae_pct_of_mean)}</span>
      </div>
      <p class="muted" style="margin-top:12px">Add up 30 snaps and the total is off by ${pct(d.totals_30.median_abs_err_pct)} (median). The 90% range shown with each estimate contained the true weight ${pct(d.intervals["90"].coverage_pct)} of the time.</p></div>`;
  };
  const cal = (rows) => rows.map((x) => `<td class="num">${pct(x.mae_pct_of_mean)}</td>`).join("");
  const ks = r.calibration_unseen_kitchen.map((x) => `<th class="num">${x.k}</th>`).join("");
  const sh = r.closer_phone_shift, pol = r.policy_unseen_kitchen, polS = sh.unseen_kitchen.policy;
  $("#evidence-body").innerHTML = `
    <div class="ev-row">
      ${panel("A kitchen it trained on", `${r.same_kitchen_test.photo.n} dishes of the official test split, cafeteria 1.`, r.same_kitchen_test)}
      ${panel("A kitchen it has never seen", `All ${r.unseen_kitchen.photo.n} dishes from cafeteria 2. None in training.`, r.unseen_kitchen)}
    </div>
    <div class="card"><h3>What scale readings buy</h3>
      <p class="muted">Average error on the kitchen's remaining dishes after it has weighed k of them (mean of 200 random draws).</p>
      <div class="scroll"><table><thead><tr><th>Scale readings so far</th>${ks}</tr></thead><tbody>
        <tr><td>Unseen kitchen, as photographed</td>${cal(r.calibration_unseen_kitchen)}</tr>
        <tr><td>Unseen kitchen, phone held 30% closer</td>${cal(sh.unseen_kitchen.calibration)}</tr>
        <tr><td>Training kitchen, phone held 30% closer</td>${cal(sh.same_kitchen_test.calibration)}</tr>
      </tbody></table></div>
      <p class="muted">A habit that biases every photo is fixed within about five readings. Learning a new kitchen's own dishes is slow: 100 readings only move ${pct(r.calibration_unseen_kitchen[0].mae_pct_of_mean, 0)} to ${pct(r.calibration_unseen_kitchen.at(-1).mae_pct_of_mean, 0)}.</p></div>
    <div class="card"><h3>The accept-or-weigh rule, replayed</h3>
      <p class="muted">${pol.streams} random sequences of ${pol.stream_length} snaps in the unseen kitchen, with the exact rule this app runs.</p>
      <div class="scroll"><table><thead><tr><th></th><th class="num">Snaps sent to the scale</th><th class="num">Ledger total off by (median)</th><th class="num">Photos only, no rule</th></tr></thead><tbody>
        <tr><td>As photographed</td><td class="num">${pct(pol.weigh_rate_pct, 0)}</td><td class="num">${pct(pol.ledger_total_abs_err_pct_median)}</td><td class="num">${pct(pol.photo_only_total_abs_err_pct_median)}</td></tr>
        <tr><td>Phone held 30% closer</td><td class="num">${pct(polS.weigh_rate_pct, 0)}</td><td class="num">${pct(polS.ledger_total_abs_err_pct_median)}</td><td class="num">${pct(polS.photo_only_total_abs_err_pct_median)}</td></tr>
      </tbody></table></div>
      <p class="muted">Where photos are unbiased the rule costs a little accuracy and a lot of weighing. Its value is the second row: a biased habit would have inflated the ledger by ${pct(polS.photo_only_total_abs_err_pct_median, 0)}, and the rule holds it to ${pct(polS.ledger_total_abs_err_pct_median)}.</p></div>
    <div class="card"><h3>What this does not show</h3><ul class="limits">
      <li>These are plates and trays in two cafeterias of one company, not bins. A top-down photo of a deep bin hides most of its contents, which is why BinSnap asks for a photo of the food before it is tipped in.</li>
      <li>One photo is off by a fifth to a third. Use single snaps to rank what is being wasted, and weekly totals for money.</li>
      <li>Which photos will be wrong is hard to predict: dropping the least confident 40% only improves error from ${pct(r.same_kitchen_test.risk_coverage[0].mae_pct_of_mean)} to ${pct(r.same_kitchen_test.risk_coverage[4].mae_pct_of_mean)}. That is why routine spot checks carry most of the safety.</li>
      <li>The "phone held closer" rows are the same real photos cropped to their central 70%, a simulation of a habit rather than new photographs.</li>
      <li>The ledger history in this demo is synthetic. No kitchen has used BinSnap yet, so there is no measured waste reduction to report.</li>
    </ul><p class="muted">Every number on this page is read from eval/results/results.json, which eval/run_eval.py regenerates from the public dataset.</p></div>`;
}

// ---------- manual log ----------
async function loadLog() {
  ITEMS = await api("/api/items");
  const opts = ITEMS.map((i) => `<option value="${i.id}">${esc(i.name)}</option>`).join("");
  for (const id of ["#item-select", "#item-select-2", "#snap-item"]) { const keep = $(id).value; $(id).innerHTML = opts; if (keep) $(id).value = keep; }
  const reasons = Object.entries(META.reasons).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  for (const id of ["#reason-select", "#snap-reason"]) { const keep = $(id).value; $(id).innerHTML = reasons; if (keep) $(id).value = keep; }
  document.querySelectorAll('input[type="date"]').forEach((i) => (i.value ||= META.today));
  const unitHint = () => { const it = ITEMS.find((i) => i.id == $("#item-select").value); $("#unit-hint").textContent = it ? it.unit : ""; };
  $("#item-select").onchange = unitHint; unitHint();
  const recent = await api("/api/waste?limit=12");
  $("#recent-body").innerHTML = recent.map((w) =>
    `<tr><td>${w.day}</td><td>${esc(w.name)}</td><td>${fmtQty(w.qty, w.unit)}</td><td>${esc(META.reasons[w.reason])}</td><td class="muted">${esc(w.note)}</td></tr>`).join("");
}
function formJSON(form) { const d = Object.fromEntries(new FormData(form)); d.item_id = +d.item_id; d.qty = +d.qty; return d; }
async function submit(form, path, msgEl, ok) {
  try { await post(path, formJSON(form)); msgEl.className = "msg"; msgEl.textContent = ok; await refresh(); }
  catch (e) { msgEl.className = "msg err"; msgEl.textContent = e.message; }
}
$("#waste-form").addEventListener("submit", (e) => { e.preventDefault(); submit(e.target, "/api/waste", $("#waste-msg"), "Added. The ledger is updated."); });
$("#prep-form").addEventListener("submit", (e) => { e.preventDefault(); submit(e.target, "/api/prep", $("#prep-msg"), "Prep saved."); });
$("#reset-demo").addEventListener("click", async () => { await post("/api/demo/reset", {}); await refresh(); $("#prep-msg").textContent = "Demo canteen reset."; });
$("#reset-kitchen").addEventListener("click", async () => { await post("/api/kitchen/reset", {}); await refresh(); $("#prep-msg").textContent = "Calibration forgotten. The next 5 snaps will ask for the scale."; });

async function refresh() { META = await api("/api/meta"); await loadLog(); await Promise.all([loadDashboard(), loadKitchen()]); }
(async () => { META = await api("/api/meta"); await loadSamples(); await refresh(); })();
