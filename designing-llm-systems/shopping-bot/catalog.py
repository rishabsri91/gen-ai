"""
Catalog loading + product-card text builder (M1 — richer product card).

Direct port of _product_text(p, "card") from advanced_rag_shopping.ipynb
(cell 9eee3c0e). Only "card" mode is kept — this app doesn't build the
thin description-only (M0 baseline) collection since the baseline isn't
one of the six concepts being ported.
"""
import json

import config

catalog = [json.loads(line) for line in open(config.CATALOG_PATH)]
golden = json.load(open(config.GOLDEN_SET_PATH))
catalog_by_sku = {p["sku_id"]: p for p in catalog}


def product_card_text(p):
    attrs = " | ".join(f"{k}: {v}" for k, v in p.get("attributes", {}).items())
    reviews = " ".join(p.get("reviews", [])[:2])
    mc = p.get("model_code", "")
    return " | ".join(x for x in [
        p["title"], p.get("brand", ""), p.get("subcategory", ""),
        mc or None, attrs, p.get("description", ""), reviews,
    ] if x)
