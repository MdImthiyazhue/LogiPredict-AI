"""LangChain tools the copilot can call.

Each tool returns text for the model plus an artifact holding the sources behind it. The
agent numbers those sources across calls so that answers can cite them as [1], [2], ...
All tools are read-only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.tools import BaseTool, tool
from pydantic import Field
from sqlalchemy import func
from sqlalchemy.orm import Session
from typing_extensions import Annotated

from backend.app.ai.knowledge_base import get_knowledge_base
from backend.app.ai.sql_guard import run_readonly
from backend.app.core.database import get_engine, session_scope
from backend.app.models.db_models import ShipmentFeature as Shipment
from backend.app.models.db_models import ShipmentScore as Score
from backend.app.schemas.prediction import PredictionInput, PredictionResponse
from backend.app.services.prediction_service import predict_single_shipment
from backend.app.services.shipment_service import get_shipments, shipment_to_dict

ShippingMode = Literal["Same Day", "First Class", "Second Class", "Standard Class"]
Market = Literal["Africa", "Europe", "LATAM", "Pacific Asia", "USCA"]
Segment = Literal["Consumer", "Corporate", "Home Office"]
GroupBy = Literal[
    "none", "shipping_mode", "market", "customer_segment", "order_region", "order_country", "order_year",
    "year_month", "order_dayofweek", "order_hour", "order_time_of_day", "payment_type", "risk_category",
]

# Promised days, and the days recorded for completed orders in the raw dataset.
SHIPPING_MODES: Dict[str, Dict[str, Any]] = {
    "Same Day": {"promised": 0, "actual": "0 if placed before 12:00, otherwise 1"},
    "First Class": {"promised": 1, "actual": "2"},
    "Second Class": {"promised": 2, "actual": "2 to 6, evenly spread"},
    "Standard Class": {"promised": 4, "actual": "2 to 6, evenly spread"},
}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass
class Source:
    """Evidence behind a tool result. ``key`` identifies the same evidence across calls."""
    key: str
    title: str
    source_type: str
    content: str
    text: str
    link: Optional[str] = None
    relevant: bool = True


@dataclass
class ToolArtifact:
    sources: List[Source] = field(default_factory=list)
    sql: Optional[str] = None


def _days_taken(mode: str, hour: int) -> str:
    """Days recorded for completed orders, resolved for the hour the order was placed."""
    return ("0" if hour < 12 else "1") if mode == "Same Day" else SHIPPING_MODES[mode]["actual"]


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            value = f"{value:,.4g}" if abs(value) < 1 else f"{value:,.2f}"
        return str("" if value is None else value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _single(source: Source, **kwargs: Any) -> tuple[str, ToolArtifact]:
    return source.text, ToolArtifact(sources=[source], **kwargs)


def _not_found(message: str) -> tuple[str, ToolArtifact]:
    return message, ToolArtifact()


def _factors(prediction: PredictionResponse) -> str:
    return "\n".join(
        f"- {c.feature_label} = {c.feature_value}: {'raises' if c.contribution > 0 else 'lowers'} risk "
        f"({c.contribution:+.2f} log-odds)"
        for c in prediction.feature_contributions[:4]
    )


def _snippet(text: str, length: int = 280) -> str:
    """Start of a passage as plain text, for a source card."""
    plain = " ".join(re.sub(r"[*`#>$|]+|:?-{3,}:?|^\s*-\s", " ", text, flags=re.MULTILINE).split())
    return plain if len(plain) <= length else plain[:length].rsplit(" ", 1)[0] + "…"


def _passage_title(title: str, section: str) -> str:
    """Document title plus the innermost heading, without its numbering."""
    heading = re.sub(r"^\d+(\.\d+)*\.?\s+", "", section.split(" > ")[-1]).rstrip(":")
    return f"{title} — {heading}" if heading else title


@tool(response_format="content_and_artifact")
def search_knowledge_base(
    query: Annotated[str, Field(description="A specific, self-contained search phrase. Resolve pronouns first.")],
    top_k: Annotated[int, Field(ge=1, le=8)] = 5,
) -> tuple[str, ToolArtifact]:
    """Search project documents: operations guide, data quality and model evaluation reports, and documents the user
    uploaded. Use for "why" and "how" questions, policies, definitions, methodology, model metrics and limitations."""
    chunks = get_knowledge_base().search(query, k=top_k)
    if not chunks:
        return _not_found("No passages matched. Try different wording.")
    sources = [
        Source(
            key=f"doc:{c.chunk_id}",
            title=_passage_title(c.title, c.section),
            source_type="document",
            content=_snippet(c.text),
            text=c.text,
            link=c.source,
            relevant=c.relevant,
        )
        for c in chunks
    ]
    return "\n\n".join(s.text for s in sources), ToolArtifact(sources=sources)


def _dimension(group_by: str) -> Any:
    if group_by == "year_month":
        return Shipment.order_year * 100 + Shipment.order_month
    if group_by == "payment_type":
        return Shipment.type
    if group_by == "risk_category":
        return Score.risk_category
    return getattr(Shipment, group_by)


def _dimension_label(group_by: str, value: Any) -> Any:
    if group_by == "year_month":
        return f"{int(value) // 100}-{int(value) % 100:02d}"
    if group_by == "order_dayofweek":
        return WEEKDAYS[int(value)]
    if group_by == "order_hour":
        return f"{int(value):02d}:00"
    return value


@tool(response_format="content_and_artifact")
def shipment_statistics(
    group_by: Annotated[GroupBy, Field(description="Dimension to break down by, or 'none' for one overall total.")] = "none",
    shipping_mode: Optional[ShippingMode] = None,
    market: Optional[Market] = None,
    customer_segment: Optional[Segment] = None,
    order_year: Annotated[Optional[int], Field(ge=2015, le=2018)] = None,
    sort_by: Literal["delay_rate", "orders", "total_value", "average_value", "group"] = "delay_rate",
    limit: Annotated[int, Field(ge=1, le=40)] = 15,
) -> tuple[str, ToolArtifact]:
    """Count historical orders, late orders, delay rate, and total and average order value, optionally grouped and filtered.
    Use this first for questions about volumes, rates, comparisons, rankings or trends."""
    orders = func.count(Shipment.order_id)
    late = func.sum(Shipment.late_delivery_risk)
    value = func.sum(Shipment.order_total_value)
    filters = {
        "shipping_mode": (Shipment.shipping_mode, shipping_mode),
        "market": (Shipment.market, market),
        "customer_segment": (Shipment.customer_segment, customer_segment),
        "order_year": (Shipment.order_year, order_year),
    }
    active = {name: wanted for name, (_, wanted) in filters.items() if wanted is not None}

    with session_scope() as db:
        dimension = None if group_by == "none" else _dimension(group_by)
        query = db.query(*([dimension.label("grp")] if dimension is not None else []), orders, late, value)
        if group_by == "risk_category":
            query = query.join(Score, Score.order_id == Shipment.order_id)
        for column, wanted in filters.values():
            if wanted is not None:
                query = query.filter(column == wanted)
        if dimension is not None:
            query = query.group_by(dimension)
        rows = query.all()

    scope = ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in active.items()) or "all orders"
    if not rows or not rows[0][-3]:
        return _not_found(f"No orders match: {scope}.")

    if group_by == "none":
        total, late_count, total_value = rows[0]
        text = (
            f"Scope: {scope}\n"
            f"- Orders: {total:,}\n- Late: {int(late_count):,} ({100 * late_count / total:.1f}%)\n"
            f"- On time: {total - int(late_count):,} ({100 - 100 * late_count / total:.1f}%)\n"
            f"- Order value: ${float(total_value):,.0f} in total, ${float(total_value) / total:,.2f} on average"
        )
    else:
        sorters = {
            "delay_rate": lambda r: -(r[2] / r[1]),
            "orders": lambda r: -r[1],
            "total_value": lambda r: -float(r[3]),
            "average_value": lambda r: -float(r[3]) / r[1],
            "group": lambda r: (r[0] is None, r[0]),
        }
        rows = sorted(rows, key=sorters[sort_by])
        label = "Month" if group_by == "year_month" else group_by.replace("order_dayofweek", "weekday").replace("order_", "").replace("_", " ").title()
        text = f"Scope: {scope}, sorted by {sort_by.replace('_', ' ')}\n\n" + _markdown_table(
            [label, "Orders", "Late", "Delay rate", "Total value", "Average value"],
            [
                (_dimension_label(group_by, g), f"{n:,}", f"{int(l):,}", f"{100 * l / n:.1f}%", f"${float(v):,.0f}", f"${float(v) / n:,.2f}")
                for g, n, l, v in rows[:limit]
            ],
        )
        if len(rows) > limit:
            text += f"\n\nShowing {limit} of {len(rows)} groups."

    title = "Shipment statistics" + ("" if group_by == "none" else f" by {group_by.replace('_', ' ')}")
    return _single(Source(
        key=f"stats:{group_by}:{sorted(active.items())}:{sort_by}:{limit}",
        title=title,
        source_type="database",
        content=f"Historical orders, {scope}.",
        text=text,
    ))


@tool(response_format="content_and_artifact")
def run_sql(
    query: Annotated[str, Field(description="One read-only SELECT statement.")],
) -> tuple[str, ToolArtifact]:
    """Run a custom read-only SQL SELECT when shipment_statistics and find_shipments cannot answer the question.
    Tables and columns are described in your instructions. At most 50 rows are returned, so aggregate in SQL."""
    sql, result = run_readonly(get_engine(), query)
    if not result.rows:
        return "The query returned no rows.", ToolArtifact(sql=sql)
    text = _markdown_table(result.columns, result.rows)
    if result.truncated:
        text += f"\n\nOnly the first {len(result.rows)} rows are shown."
    return _single(Source(key=f"sql:{sql}", title="Custom database query", source_type="database", content=sql, text=text), sql=sql)


def _load_shipment(db: Session, order_id: int) -> Optional[Dict[str, Any]]:
    record = db.query(Shipment).filter(Shipment.order_id == order_id).first()
    return shipment_to_dict(record) if record else None


@tool(response_format="content_and_artifact")
def get_shipment(order_id: Annotated[int, Field(ge=1)]) -> tuple[str, ToolArtifact]:
    """Look up one order: its details, what actually happened, the model's delay probability and the main factors
    behind that prediction."""
    with session_scope() as db:
        data = _load_shipment(db, order_id)
    if data is None:
        return _not_found(f"Order #{order_id} is not in the database.")

    prediction = predict_single_shipment(PredictionInput(**{**data, "save_to_history": False}))
    was_late = data["late_delivery_risk"] == 1
    agrees = prediction.predicted_class == data["late_delivery_risk"]
    promised = data["days_for_shipment_scheduled"]
    text = (
        f"**Order #{order_id}**\n"
        f"- Placed: {data['order_date']:%Y-%m-%d %H:%M}\n"
        f"- Shipping mode: {data['shipping_mode']} (promised in {promised} day{'' if promised == 1 else 's'})\n"
        f"- Destination: {data['order_city']}, {data['order_country']} ({data['order_region']}, {data['market']})\n"
        f"- Customer segment: {data['customer_segment']}\n"
        f"- Value: ${data['order_total_value']:,.2f} for {data['total_quantity']} item(s)\n"
        f"- Actual outcome: {'late' if was_late else 'on time'}\n"
        f"- Predicted delay probability: {prediction.predicted_probability:.1%} ({prediction.risk_category}), "
        f"which {'matches' if agrees else 'does not match'} the outcome\n\n"
        f"Main factors in the prediction:\n{_factors(prediction)}"
    )
    return _single(Source(
        key=f"order:{order_id}",
        title=f"Order #{order_id}",
        source_type="shipment",
        content=f"{data['shipping_mode']} to {data['order_city']}, {data['order_country']}; {'late' if was_late else 'on time'}; "
                f"predicted {prediction.predicted_probability:.1%}.",
        text=text,
        link=f"order:{order_id}",
    ))


@tool(response_format="content_and_artifact")
def find_shipments(
    min_probability: Annotated[Optional[float], Field(ge=0, le=1, description="Minimum predicted delay probability.")] = None,
    shipping_mode: Optional[ShippingMode] = None,
    market: Optional[Market] = None,
    customer_segment: Optional[Segment] = None,
    min_value: Annotated[Optional[float], Field(ge=0, description="Minimum order value in USD.")] = None,
    search: Annotated[Optional[str], Field(description="Destination or customer city, or destination country in Spanish.")] = None,
    sort_by: Literal["predicted_probability", "order_total_value", "order_date"] = "predicted_probability",
    limit: Annotated[int, Field(ge=1, le=20)] = 8,
) -> tuple[str, ToolArtifact]:
    """List individual orders that match filters, such as the riskiest or most valuable ones to review."""
    with session_scope() as db:
        page = get_shipments(
            db, page=1, page_size=max(limit, 5), search=search, shipping_mode=shipping_mode, market=market,
            customer_segment=customer_segment, min_probability=min_probability, min_value=min_value,
            sort_by=sort_by, sort_dir="desc",
        )
    if not page.items:
        return _not_found("No orders match those filters.")
    text = f"{page.total:,} orders match. Top {min(limit, len(page.items))} by {sort_by.replace('_', ' ')}:\n\n" + _markdown_table(
        ["Order", "Date", "Mode", "Destination", "Value", "Delay probability", "Actual outcome"],
        [
            (
                f"#{i.order_id}", f"{i.order_date:%Y-%m-%d}", i.shipping_mode, f"{i.order_city}, {i.market}",
                f"${i.order_total_value:,.2f}",
                f"{i.predicted_probability:.1%}" if i.predicted_probability is not None else "not scored",
                "late" if i.late_delivery_risk else "on time",
            )
            for i in page.items[:limit]
        ],
    )
    filters = (min_probability, shipping_mode, market, customer_segment, min_value, search, sort_by, limit)
    return _single(Source(
        key=f"find:{filters}", title="Matching orders", source_type="database",
        content=f"{page.total:,} orders match the filters.", text=text,
    ))


def _typical_destination(db: Session, market: str) -> Dict[str, Any]:
    """Most common region and country for a market, so a hypothetical order is geographically consistent."""
    row = (
        db.query(Shipment.order_region, Shipment.order_country, Shipment.is_domestic_destination)
        .filter(Shipment.market == market)
        .group_by(Shipment.order_region, Shipment.order_country, Shipment.is_domestic_destination)
        .order_by(func.count().desc())
        .first()
    )
    return {"order_region": row[0], "order_country": row[1], "is_domestic_destination": row[2]} if row else {}


def _hypothetical(mode: str, hour: int, market: str, segment: str, value: float, quantity: int) -> Dict[str, Any]:
    with session_scope() as db:
        destination = _typical_destination(db, market)
    return {
        "shipping_mode": mode, "order_hour": hour, "market": market, "customer_segment": segment,
        "order_total_value": value, "gross_order_value": value, "total_quantity": quantity,
        "average_item_price": value / quantity, "average_quantity_per_item": float(quantity), **destination,
    }


def _score(data: Dict[str, Any]) -> PredictionResponse:
    return predict_single_shipment(PredictionInput(**{**data, "save_to_history": False}))


@tool(response_format="content_and_artifact")
def predict_delay_risk(
    shipping_mode: ShippingMode,
    order_hour: Annotated[int, Field(ge=0, le=23, description="Hour the order is placed, 0 to 23.")] = 10,
    market: Market = "Europe",
    customer_segment: Segment = "Consumer",
    order_value: Annotated[float, Field(gt=0)] = 200.0,
    quantity: Annotated[int, Field(ge=1)] = 1,
) -> tuple[str, ToolArtifact]:
    """Predict the delay probability of a hypothetical new order with the trained CatBoost model."""
    prediction = _score(_hypothetical(shipping_mode, order_hour, market, customer_segment, order_value, quantity))
    facts = SHIPPING_MODES[shipping_mode]
    text = (
        f"**{shipping_mode} order placed at {order_hour:02d}:00** ({market}, {customer_segment}, ${order_value:,.2f}, "
        f"{quantity} item(s))\n"
        f"- Probability of missing the promised window: {prediction.predicted_probability:.1%} ({prediction.risk_category})\n"
        f"- Promised days: {facts['promised']}. Days taken historically: {_days_taken(shipping_mode, order_hour)}\n\n"
        f"Main factors:\n{_factors(prediction)}"
    )
    inputs = (shipping_mode, order_hour, market, customer_segment, order_value, quantity)
    return _single(Source(
        key=f"predict:{inputs}", title=f"Model prediction: {shipping_mode} at {order_hour:02d}:00", source_type="prediction",
        content=f"Delay probability {prediction.predicted_probability:.1%}, {prediction.risk_category}.", text=text,
    ))


@tool(response_format="content_and_artifact")
def compare_shipping_modes(
    order_id: Annotated[Optional[int], Field(ge=1, description="Existing order to re-score under each mode.")] = None,
    order_hour: Annotated[int, Field(ge=0, le=23, description="Used only without an order_id.")] = 10,
    market: Annotated[Market, Field(description="Used only without an order_id.")] = "Europe",
) -> tuple[str, ToolArtifact]:
    """What-if analysis: score the same order under all four shipping modes. Use for "should I switch", "which mode is
    best" and "what if" questions."""
    if order_id is not None:
        with session_scope() as db:
            base = _load_shipment(db, order_id)
        if base is None:
            return _not_found(f"Order #{order_id} is not in the database.")
        heading = f"Order #{order_id} (shipped {base['shipping_mode']}, placed in the {base['order_hour']:02d}:00 hour)"
    else:
        base = _hypothetical("Standard Class", order_hour, market, "Consumer", 200.0, 1)
        heading = f"New order placed at {order_hour:02d}:00, {market}"

    rows = []
    for mode, facts in SHIPPING_MODES.items():
        variant = {
            **base, "shipping_mode": mode, "days_for_shipment_scheduled": facts["promised"],
            "is_expedited_shipping": int(mode in ("Same Day", "First Class")),
        }
        rows.append((mode, facts["promised"], _days_taken(mode, base["order_hour"]), f"{_score(variant).predicted_probability:.1%}"))
    text = (
        f"**{heading}**\n\n"
        + _markdown_table(["Mode", "Promised days", "Days taken historically", "Probability of missing the promise"], rows)
        + f"\n\nFastest: Same Day ({_days_taken('Same Day', base['order_hour'])} day(s)), then First Class (2 days). "
        "Safest promise: the lowest probability. Each probability is measured against that mode's own promise, so a lower "
        "number does not mean a faster delivery. To meet a deadline, go by the days taken, not the days promised: "
        "next-day delivery is only realistic with Same Day, two-day delivery with Same Day or First Class."
    )
    return _single(Source(
        key=f"compare:{order_id or (order_hour, market)}", title="Shipping mode comparison", source_type="prediction",
        content=f"{heading}: " + ", ".join(f"{r[0]} {r[3]}" for r in rows), text=text,
    ))


TOOLS: List[BaseTool] = [
    search_knowledge_base, shipment_statistics, find_shipments, get_shipment,
    predict_delay_risk, compare_shipping_modes, run_sql,
]
TOOLS_BY_NAME: Dict[str, BaseTool] = {t.name: t for t in TOOLS}
