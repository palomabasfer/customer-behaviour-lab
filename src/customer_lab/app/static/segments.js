/* Segments: what the K-means groups look like, and how k was judged. */
"use strict";

function renderSegments(root) {
  const s = App.results.segmentation;
  if (!s) { root.append(noResults()); return; }
  const rows = s.segments;
  const maxShare = Math.max(...rows.map((g) => g.future_revenue_share)) * 1.1;
  const table = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["Segment", "Customers", "Recency", "Orders", "Spend", "Active next", "Traits"].map((t, i) => h("th", { class: i > 0 && i < 6 ? "num" : "" }, t)))),
    h("tbody", {}, rows.map((g) => h("tr", {}, h("td", {}, g.name), h("td", { class: "num" }, `${g.n.toLocaleString("en")} (${pct(g.share, 0)})`), h("td", { class: "num" }, g.median.recency.toFixed(0) + " d"), h("td", { class: "num" }, g.median.frequency.toFixed(0)), h("td", { class: "num" }, money(g.median.monetary)), h("td", { class: "num" }, pct(g.future_active, 0)), h("td", {}, g.traits)))));
  const bars = (key, colour) => barRows(rows.map((g) => ({ label: g.name, sub: g.traits, value: g[key], text: pct(g[key], 0), color: hex(colour) })), { min: 0, max: key === "share" ? maxShare : maxShare });
  const sweep = s.sweep, chart = h("div");
  const mk = (id, name, colour, key) => ({ id, name, color: hex(colour), points: sweep.map((r) => ({ x: r.k, y: r[key] })) });
  lineChart(chart, { series: [mk("sil", "Silhouette", "logistic", "silhouette"), mk("stab", "Stability (ARI)", "forest", "stability"), mk("eta", "η² on holdout revenue", "cal", "eta2")], marker: true, height: 260, label: "Choosing k for K-means",
    x: { domain: [sweep[0].k - 0.4, sweep[sweep.length - 1].k + 0.4], ticks: sweep.map((r) => r.k), label: "number of segments k" }, y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: (v) => v.toFixed(2), label: "" }, tooltipTitle: (x) => `k = ${x}` });
  root.append(sectionHead("The segments", `K-means on six log-scaled, standardised behaviours of ${s.n_customers.toLocaleString("en")} customers, ordered from most to least valuable. Medians shown; "next" columns use the ${App.meta.holdout_days} days after ${App.meta.cutoff}, which the segmentation never saw.`),
    h("div", { class: "card flush", style: { overflowX: "auto", padding: "12px 16px" } }, table),
    h("div", { class: "two", style: { marginTop: "18px" } },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Share of next-period revenue"), bars("future_revenue_share", "cal")),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Share of customers"), bars("share", "logistic"))),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("p", { class: "sub-title" }, "How many segments?"), chart, h("p", { class: "note" }, "No sharp elbow means the data do not dictate k: customers lie on a continuum. k = 5 is a convenience, not a discovery.")));
}
