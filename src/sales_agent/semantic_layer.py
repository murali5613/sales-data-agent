"""Semantic metric glossary and SQL correctness rules for the Olist schema."""

from __future__ import annotations

METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "gmv": {
        "name": "Gross Merchandise Value (GMV)",
        "definition": "Total value of delivered orders including item price and freight value.",
        "sql_formula": "SUM(oi.price + oi.freight_value) WHERE o.order_status = 'delivered'",
        "caveat": "Never join order_payments or order_reviews directly onto order_items without pre-aggregating by order_id — causes 1-to-many join fan-out and double-counts GMV.",
    },
    "item_revenue": {
        "name": "Item Revenue (Product Sales)",
        "definition": "Total product price excluding shipping freight for delivered orders.",
        "sql_formula": "SUM(oi.price) WHERE o.order_status = 'delivered'",
        "caveat": "Always filter order_status = 'delivered' unless explicitly asked about all/canceled orders.",
    },
    "freight_revenue": {
        "name": "Freight Revenue",
        "definition": "Total shipping charges billed on delivered order items.",
        "sql_formula": "SUM(oi.freight_value) WHERE o.order_status = 'delivered'",
        "caveat": "Aggregate at order_items grain.",
    },
    "aov": {
        "name": "Average Order Value (AOV)",
        "definition": "Average delivered order total (item price + freight) across distinct delivered orders.",
        "sql_formula": "SUM(oi.price + oi.freight_value) / COUNT(DISTINCT o.order_id) WHERE o.order_status = 'delivered'",
        "caveat": "Do NOT take AVG(oi.price) — that computes average item price, not average order value.",
    },
    "repeat_purchase_rate": {
        "name": "Repeat Purchase Rate",
        "definition": "Share of unique customers (customer_unique_id) with 2 or more delivered orders.",
        "sql_formula": "100.0 * COUNT(DISTINCT CASE WHEN cnt >= 2 THEN customer_unique_id END) / COUNT(DISTINCT customer_unique_id)",
        "caveat": "Use customers.customer_unique_id — NEVER customers.customer_id (which is regenerated per order).",
    },
    "late_delivery_rate": {
        "name": "Late Delivery Rate",
        "definition": "Percentage of delivered orders delivered on a calendar date strictly after the estimated delivery date.",
        "sql_formula": "100.0 * AVG(CASE WHEN date(order_delivered_customer_date) > date(order_estimated_delivery_date) THEN 1.0 ELSE 0.0 END)",
        "caveat": "Compare date(...) values (NOT raw timestamps — order_estimated_delivery_date is stored at 00:00:00, so raw > wrongly marks same-day deliveries as late). Filter order_status = 'delivered' AND both dates IS NOT NULL.",
    },
    "avg_delivery_days": {
        "name": "Average Delivery Time (Days)",
        "definition": "Mean elapsed days between order_purchase_timestamp and order_delivered_customer_date.",
        "sql_formula": "AVG(julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp))",
        "caveat": "Filter delivered orders with non-null delivery date.",
    },
    "avg_review_score": {
        "name": "Average Review Score",
        "definition": "Mean customer satisfaction score (1–5) deduplicated to order grain.",
        "sql_formula": "WITH r AS (SELECT order_id, AVG(review_score) AS review_score FROM order_reviews GROUP BY order_id) SELECT AVG(review_score) FROM r",
        "caveat": "Some orders have multiple review rows; deduplicate order_reviews by order_id before joining.",
    },
    "cancellation_rate": {
        "name": "Order Cancellation Rate",
        "definition": "Share of all placed orders with order_status = 'canceled'.",
        "sql_formula": "100.0 * SUM(CASE WHEN order_status = 'canceled' THEN 1.0 ELSE 0.0 END) / COUNT(*)",
        "caveat": "Compute over ALL orders (do not pre-filter to delivered).",
    },
    "payment_total": {
        "name": "Total Payment Value",
        "definition": "Sum of all recorded payment installments/vouchers across order_payments.",
        "sql_formula": "SUM(payment_value) FROM order_payments",
        "caveat": "An order can have multiple payment rows (e.g. voucher + credit card). Pre-aggregate by order_id before joining orders or items.",
    },
}


def lookup_metric(query: str) -> dict:
    """Fuzzy keyword lookup over canonical business metric definitions."""
    q = query.strip().lower()
    if q in METRIC_DEFINITIONS:
        return {"metric_key": q, **METRIC_DEFINITIONS[q]}

    matches = []
    for key, info in METRIC_DEFINITIONS.items():
        haystack = f"{key} {info['name']} {info['definition']}".lower()
        if any(tok in haystack for tok in q.replace("_", " ").split() if len(tok) > 2):
            matches.append({"metric_key": key, **info})

    if matches:
        return {"matches": matches}
    return {"matches": [], "available_metrics": list(METRIC_DEFINITIONS.keys())}
