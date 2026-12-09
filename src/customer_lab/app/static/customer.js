/* Customer: one customer's profile, the model's forecast, and what actually happened. */
"use strict";

async function renderCustomer(root) {
  root.append(sectionHead("Look up a customer", `The forecast is made from orders before ${App.meta.cutoff} and compared with the next ${App.meta.holdout_days} days.`), loading("Preparing the models"));
  let examples;
  try { examples = await api("/api/examples"); } catch (error) { root.lastChild.replaceWith(h("div", { class: "loading-screen err" }, error.message)); return; }
  root.lastChild.remove();
  const out = h("div", { "aria-live": "polite" });
  const input = h("input", { class: "field", type: "text", inputmode: "numeric", placeholder: "Customer id, e.g. 12347", "aria-label": "Customer id" });
  const go = async (id) => {
    input.value = id;
    out.replaceChildren(loading("Looking up"));
    try { out.replaceChildren(customerView(await api("/api/customer/" + encodeURIComponent(id)))); }
    catch (error) { out.replaceChildren(h("div", { class: "notice err" }, error.message)); }
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") go(input.value.trim()); });
  root.append(h("div", { class: "searchbar" }, input, h("button", { class: "btn primary", onclick: () => go(input.value.trim()) }, "Look up")),
    h("div", { class: "examples" }, h("span", { class: "muted" }, `${examples.n_customers.toLocaleString("en")} customers. Try: `), ...examples.examples.map((e) => h("button", { class: "chip", onclick: () => go(String(e.id)) }, e.label))), out);
  go(String(examples.examples[0].id));
}

function customerView(r) {
  const p = r.prediction, a = r.actual, f = r.facts;
  const hist = r.history, top = Math.max(...hist.map((x) => x.revenue), 1) * 1.1;
  const before = { id: "before", name: "Orders before the cutoff", color: hex("logistic"), points: hist.filter((x) => !x.holdout).map((x, i) => ({ x: i, y: x.revenue })) };
  const after = { id: "after", name: "Next period (actual)", color: hex("cal"), points: hist.map((x, i) => ({ x: i, y: x.revenue })).filter((_, i) => hist[i].holdout || i === hist.findIndex((x) => x.holdout) - 1) };
  const chart = h("div");
  lineChart(chart, { series: [before, after], marker: true, height: 250, label: "Monthly revenue",
    x: { domain: [0, hist.length - 1], ticks: hist.map((_, i) => i).filter((i) => i % 4 === 0), format: (i) => hist[Math.round(i)].month, label: "month" },
    y: { domain: [0, top], ticks: [0, 0.5, 1].map((t) => Math.round(t * top)), format: (v) => "£" + compact(v), tooltipFormat: money, label: "revenue" }, tooltipTitle: (x) => hist[Math.round(x)].month });
  const facts = Object.entries(r.labels).map(([k, label]) => h("div", { class: "stat" }, h("div", { class: "k" }, label), h("div", { class: "v num" }, k === "return_share" ? pct(f[k], 0) : k === "monetary" || k === "basket_value" ? money(f[k]) : Math.round(f[k]).toLocaleString("en"))));
  const diff = a.revenue - p.revenue;
  return h("div", {},
    h("div", { class: "two" },
      h("div", { class: "card" }, h("div", { class: "eyebrow" }, `Customer ${r.id} · ${r.country}`), h("div", { class: "bigp num" }, money(p.revenue)),
        h("p", { class: "muted", style: { margin: "6px 0 12px" } }, `forecast revenue, next ${r.holdout_days} days (${(p.revenue_percentile * 100).toFixed(0)}th percentile)`),
        h("span", { class: "verdict neutral" }, `${r.segment.name}: ${r.segment.traits}`),
        h("div", { class: "stat-row" },
          h("div", { class: "stat" }, h("div", { class: "k" }, "Still active (BG/NBD)"), h("div", { class: "v num" }, pct(p.p_alive, 0))),
          h("div", { class: "stat" }, h("div", { class: "k" }, "Expected visits"), h("div", { class: "v num" }, p.visits.toFixed(1)))),
        h("p", { class: "note" }, "Probability that the customer has not yet stopped buying, and expected purchase days in the period.")),
      h("div", { class: "card" }, h("div", { class: "eyebrow" }, "What actually happened"), h("div", { class: "bigp num" }, money(a.revenue)),
        h("p", { class: "muted", style: { margin: "6px 0 12px" } }, `${a.visits} purchase day${a.visits === 1 ? "" : "s"} in the same period`),
        h("span", { class: "verdict " + (Math.abs(diff) < Math.max(50, 0.25 * p.revenue) ? "yes" : "no") }, diff >= 0 ? `${money(diff)} above the forecast` : `${money(-diff)} below the forecast`),
        h("p", { class: "note" }, "A single customer is a noisy test. The forecast is judged on thousands of customers on the Results page."))),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("p", { class: "sub-title" }, "Monthly revenue"), chart),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("p", { class: "sub-title" }, "Profile at the cutoff"), h("div", { class: "stat-row" }, ...facts)));
}
