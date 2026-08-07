import panel as pn
import pandas as pd
import numpy as np

pn.extension(sizing_mode="stretch_width")

title = pn.pane.Markdown("# 📊 Customer Behaviour & Segmentation Executive Lab", style={'color': '#1e3a8a'})
subtitle = pn.pane.Markdown("Deep Autoencoder Latent Embeddings + UMAP + HDBSCAN + Cohort Retention Analysis")

retention_data = pd.DataFrame({
    'Cohort': ['2026-01', '2026-02', '2026-03'],
    'Month_0': [100.0, 100.0, 100.0],
    'Month_1': [82.5, 84.1, 81.9],
    'Month_2': [71.2, 73.0, np.nan]
})

table = pn.widgets.Tabulator(retention_data, name="Cohort Retention Matrix (%)")
card_vip = pn.Card(pn.pane.Markdown("**High-Value VIPs**: 40% of customer base, low price sensitivity."), title="Segment 0: VIP Loyalists")
card_price = pn.Card(pn.pane.Markdown("**Discount Shoppers**: 35% of customer base, high coupon response."), title="Segment 1: Price Sensitive")

app = pn.Column(title, subtitle, table, pn.Row(card_vip, card_price))

if __name__ == '__main__':
    app.show(port=5006)
