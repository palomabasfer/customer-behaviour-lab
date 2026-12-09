/* Cohorts: retention by acquisition quarter, straight from the order history. */
"use strict";

function renderCohorts(root) {
  const co = App.results.cohorts;
  if (!co) { root.append(noResults()); return; }
  const months = Array.from({ length: co.months - 1 }, (_, i) => i + 1);
  const head = h("tr", {}, h("th", {}, "Cohort"), h("th", { class: "num" }, "Customers"), ...months.map((m) => h("th", { class: "num" }, "M" + m)));
  const body = co.cohorts.map((c) => h("tr", {}, h("td", {}, c.cohort), h("td", { class: "num" }, c.size.toLocaleString("en")),
    ...months.map((m) => { const v = c.retention[m]; return v === null || v === undefined ? h("td", { class: "cell" }, "") : h("td", { class: "cell num", style: { background: `color-mix(in srgb, var(--accent) ${Math.round(Math.min(v / 0.5, 1) * 85)}%, transparent)`, textAlign: "center" }, title: `${c.cohort}, month ${m}: ${pct(v)}` }, (v * 100).toFixed(0)); })));
  const summary = Object.entries(co.summary).map(([m, v]) => h("div", { class: "stat" }, h("div", { class: "k" }, `Month ${m}`), h("div", { class: "v num" }, pct(v)), h("div", { class: "n" }, "order again that month")));
  root.append(sectionHead("Retention by acquisition cohort", "Share of each quarter's new customers who place an order in each later month. Blank cells are not yet observable."),
    h("div", { class: "card" }, h("div", { class: "stat-row" }, ...summary), h("div", { style: { overflowX: "auto", marginTop: "16px" } }, h("table", { class: "heat" }, h("thead", {}, head), h("tbody", {}, body))),
      h("p", { class: "note" }, "Cells show percent. The first cohort (2009 Q4) includes customers who joined before the data starts, and November orders from the Christmas peak lift later cohorts.")),
    findingsList(App.results.findings.cohorts));
}
