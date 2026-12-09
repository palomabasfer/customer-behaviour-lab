/* Results: segmentation judged out of time, lifetime value against what happened. */
"use strict";

const SEG_NAMES = { rfm_rule: "RFM score rule", kmeans: "K-means", pca_gmm: "PCA + Gaussian mixture", autoencoder_kmeans: "Autoencoder + K-means", hdbscan: "HDBSCAN" };
const SEG_COLOUR = { rfm_rule: "oracle", kmeans: "logistic", pca_gmm: "boosting", autoencoder_kmeans: "forest", hdbscan: "cal" };
const CLV_NAMES = { naive: "Naive rate × order value", bgnbd: "BG/NBD + Gamma-Gamma", lightgbm: "LightGBM (out of fold)" };
const CLV_COLOUR = { naive: "oracle", bgnbd: "logistic", lightgbm: "forest" };
const money = (v) => "£" + Math.round(v).toLocaleString("en");

function renderOverview(root) {
  const { segmentation: s, clv: c, findings } = App.results;
  if (!s || !c) { root.append(noResults()); return; }
  root.append(hero(s, c), kpis(s, c), segmentationSection(s, findings.segmentation), clvSection(c, findings.clv));
}

function hero(s, c) {
  const steps = [["Real transactions", `${s.n_customers.toLocaleString("en")} customers of a UK online shop, 2009–2011`],
    ["Judged out of time", `Built on the past, scored on the next ${Math.round(c.horizon_weeks)} weeks`],
    ["Honest baselines", "A textbook RFM rule and a naive rate, not strawmen"], ["Uncertainty everywhere", "Customer bootstrap intervals and paired tests"]];
  return h("section", { class: "hero" },
    h("div", {},
      h("div", { class: "eyebrow" }, "Segmentation · cohorts · lifetime value"),
      h("h1", {}, "Customer analytics, ", h("span", { class: "grad" }, "tested on the future.")),
      h("p", { class: "lede" }, "Do customer segments say anything about what customers do next, and how well can their value be forecast? Every claim is checked against a holdout period the models never saw."),
      h("div", { class: "hero-actions" }, h("a", { class: "btn primary", href: "#/customer" }, "Look up a customer"), h("a", { class: "btn", href: "#/segments" }, "See the segments"))),
    h("div", { class: "card", style: { alignSelf: "stretch", display: "grid", alignContent: "center", gap: "12px" } },
      h("div", { class: "eyebrow" }, "What is inside"),
      ...steps.map(([t, d], i) => h("div", { style: { display: "flex", gap: "12px", alignItems: "flex-start" } }, h("span", { class: "badge good num" }, i + 1), h("div", {}, h("div", { style: { fontWeight: 620 } }, t), h("div", { class: "muted", style: { fontSize: "13px" } }, d))))));
}

function kpis(s, c) {
  const cards = [
    ["RFM rule η²", s.methods.rfm_rule.eta2.point, 3, "variance of next-period revenue explained by its segments", "var(--oracle)", ""],
    ["K-means η²", s.methods.kmeans.eta2.point, 3, `k = ${s.k}; same measure, same customers`, "var(--logistic)", ""],
    ["BG/NBD ranking", c.revenue.bgnbd.spearman.point, 3, "Spearman with next-period revenue", "var(--forest)", ""],
    [`Top ${(c.top_share * 100).toFixed(0)}% captures`, c.revenue.bgnbd.top_capture.point * 100, 1, "of next-period revenue, ranked by BG/NBD", "var(--cal)", "%"],
  ];
  const grid = h("div", { class: "grid cols-4", style: { marginTop: "36px" } });
  for (const [lbl, value, digits, sub, colour, suffix] of cards) {
    const out = h("div", { class: "value num" }, "–");
    grid.append(h("div", { class: "card kpi", style: { "--kpi": colour } }, h("div", { class: "label" }, lbl), out, h("div", { class: "sub" }, sub)));
    countUp(out, value, digits, "", 900);
    if (suffix) setTimeout(() => out.append(h("span", { class: "unit" }, suffix)), 950);
  }
  return grid;
}

function segmentationSection(s, findings) {
  const names = Object.keys(s.methods);
  const max = Math.ceil(Math.max(...names.map((n) => s.methods[n].eta2.high)) * 20) / 20;
  const rows = names.map((n) => { const m = s.methods[n]; return { label: SEG_NAMES[n], sub: `${m.n_segments} segments${m.noise_share ? ` · ${pct(m.noise_share, 0)} noise` : ""} · stability ${m.stability_ari.mean.toFixed(2)}`, value: m.eta2.point, low: m.eta2.low, high: m.eta2.high, text: m.eta2.point.toFixed(3), color: hex(SEG_COLOUR[n]) }; });
  const stab = names.map((n) => ({ label: SEG_NAMES[n], sub: `silhouette ${s.methods[n].silhouette === null ? "–" : s.methods[n].silhouette.toFixed(2)}`, value: s.methods[n].stability_ari.mean, low: s.methods[n].stability_ari.low, high: s.methods[n].stability_ari.high, text: s.methods[n].stability_ari.mean.toFixed(2), color: hex(SEG_COLOUR[n]) }));
  return h("section", { class: "section" },
    sectionHead("Do segments predict the next six months?", "Segments are built from the past only. η² is the share of the variance of next-period log revenue that falls between segments: a segmentation that means nothing scores near zero."),
    h("div", { class: "two" },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Out-of-time η² with 95% interval"), barRows(rows, { min: 0, max }), h("p", { class: "note" }, "Interval from resampling customers. Same number of segments (5) wherever the method allows it.")),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Stability: agreement between two 80% subsamples (ARI)"), barRows(stab, { min: 0, max: 1 }), h("p", { class: "note" }, "1 means the same customers are grouped together every time."))),
    findingsList(findings));
}

function clvSection(c, findings) {
  const ids = ["naive", "bgnbd", "lightgbm"];
  const lo = Math.floor(Math.min(...ids.map((i) => c.revenue[i].spearman.low)) * 20 - 1) / 20, hi = Math.min(1, Math.ceil(Math.max(...ids.map((i) => c.revenue[i].spearman.high)) * 20 + 1) / 20);
  const bars = barRows(ids.map((i) => ({ label: CLV_NAMES[i], sub: `top ${(c.top_share * 100).toFixed(0)}% captures ${pct(c.revenue[i].top_capture.point, 0)}`, value: c.revenue[i].spearman.point, low: c.revenue[i].spearman.low, high: c.revenue[i].spearman.high, text: c.revenue[i].spearman.point.toFixed(3), color: hex(CLV_COLOUR[i]) })), { min: lo, max: hi });
  const cal = c.calibration_revenue, top = Math.max(...ids.flatMap((i) => cal[i].map((r) => Math.max(r.predicted, r.actual)))) * 1.05;
  const series = [{ id: "actual", name: "Actual", color: hex("text"), points: cal.bgnbd.map((r, i) => ({ x: i + 1, y: r.actual })) },
    ...ids.map((i) => ({ id: i, name: CLV_NAMES[i], color: hex(CLV_COLOUR[i]), dash: "5 4", points: cal[i].map((r, k) => ({ x: k + 1, y: r.predicted })) }))];
  const chart = h("div");
  lineChart(chart, { series, marker: true, height: 290, label: "Average revenue by decile of predicted value",
    x: { domain: [0.6, 10.4], ticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], label: "decile of predicted revenue (10 = highest)" },
    y: { domain: [0, top], ticks: [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * top)), format: (v) => "£" + compact(v), tooltipFormat: money, label: "average revenue next period" }, tooltipTitle: (x) => `Decile ${x}` });
  const hist = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["Customers with", "Actual", "BG/NBD", "Naive"].map((t, i) => h("th", { class: i ? "num" : "" }, t)))),
    h("tbody", {}, c.by_history.map((r) => h("tr", {}, h("td", {}, `${r.group} (${r.n.toLocaleString("en")})`), h("td", { class: "num" }, r.actual.toFixed(2)), h("td", { class: "num" }, r.predicted.toFixed(2)), h("td", { class: "num" }, r.naive.toFixed(2))))));
  return h("section", { class: "section" },
    sectionHead("How well can lifetime value be forecast?", `Models fitted on orders before ${App.meta.cutoff}; revenue compared with the next ${Math.round(c.horizon_weeks)} weeks.`),
    h("div", { class: "two" },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Spearman with next-period revenue"), bars, h("p", { class: "note" }, `Axis starts at ${lo.toFixed(2)}.`)),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Calibration by predicted decile"), chart)),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("p", { class: "sub-title" }, "Expected number of visits next period, by order history"), hist),
    findingsList(findings));
}
