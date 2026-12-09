/* Method: what was done, and what it cannot say. */
"use strict";

function renderMethod(root) {
  const card = (t, items) => h("div", { class: "card" }, h("h3", {}, t), h("ul", { class: "findings" }, items.map((x) => h("li", { html: inline(x) }))));
  root.append(sectionHead("Method and limits", "Everything on these pages is computed by `make benchmark report` from one public dataset."),
    h("div", { class: "two" },
      card("Data and split", [
        "**Data**: UCI Online Retail II, 1,044,848 invoice lines from a UK online gift shop, December 2009 to December 2011. Lines without a customer id, non-product codes, duplicates and the week where the two source sheets overlap are removed.",
        `**Out-of-time split**: everything before ${App.meta.cutoff} is the past; the following ${App.meta.holdout_days} days are the holdout. Features, segments and model parameters never see the holdout.`,
      ]),
      card("Segmentation", [
        "**Methods**: an RFM score rule, K-means, PCA + Gaussian mixture, an autoencoder (sklearn MLP bottleneck) + K-means, and HDBSCAN.",
        "**Judged by**: silhouette, stability (ARI between 80% subsamples) and η² of next-period log revenue, with customer-bootstrap intervals and paired differences against the RFM rule.",
      ]),
      card("Lifetime value", [
        "**BG/NBD** (Fader, Hardie and Lee, 2005) for the number of purchase days and **Gamma-Gamma** for order value, both fitted by maximum likelihood here.",
        "**Baselines**: past purchase rate × average order, and a LightGBM model with five-fold out-of-fold predictions.",
      ]),
      card("Cohorts", ["Quarterly acquisition cohorts; retention is the share of a cohort ordering in each later month, shown only where the whole cohort is observable."])),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("h3", {}, "What this cannot tell you"), h("ul", { class: "findings" }, [
      "One shop, mostly wholesale-style gift buyers: results need not transfer to other retailers.",
      "The data start in December 2009, so earlier customers look like new ones in the first cohort.",
      "A single holdout window that includes the Christmas peak; a different window could rank methods differently.",
      "Customers without an id (23% of lines) are excluded, so totals understate shop revenue.",
    ].map((x) => h("li", { html: inline(x) })))));
}
