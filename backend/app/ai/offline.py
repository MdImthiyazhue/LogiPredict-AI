"""Rule-based stand-in for the language model.

It plays the same role in the agent graph as a chat model: given the conversation it either
requests tools or writes an answer. Answers are assembled from tool output and quoted
passages, so they are accurate but not conversational.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from backend.app.ai.knowledge_base import tokenize

MODES = {
    "Same Day": r"same[\s-]?day", "First Class": r"first[\s-]?class",
    "Second Class": r"second[\s-]?class", "Standard Class": r"standard([\s-]?class)?",
}
MARKETS = {
    "Africa": r"africa", "Europe": r"europe", "LATAM": r"latam|latin america|south america",
    "Pacific Asia": r"asia|pacific|apac", "USCA": r"\busca\b|\busa\b|united states|canada|north america",
}
SEGMENTS = {"Consumer": r"\bconsumers?\b", "Corporate": r"corporate", "Home Office": r"home office"}
GROUPS = (
    ("risk_category", r"risk (tier|categor|level)"),
    ("shipping_mode", r"(shipping|delivery|fulfil?lment) (mode|method|class|option|tier)|\bmodes?\b"),
    ("customer_segment", r"segment"),
    ("order_region", r"region"),
    ("order_country", r"countr"),
    ("year_month", r"month|trend|over time"),
    ("order_dayofweek", r"weekday|day of (the )?week|weekend"),
    ("order_time_of_day", r"time of day"),
    ("order_hour", r"\bhours?\b|hourly"),
    ("payment_type", r"payment"),
    ("order_year", r"\byears?\b|yearly|annual"),
    ("market", r"market|geograph"),
)

_MODEL = (
    r"\b(model|auc|roc|precision|recall|f1|brier|threshold|calibrat|shap|feature|leak|overfit|baseline|catboost|xgboost|"
    r"lightgbm|logistic|train|validation|audit|limitation|clean|duplicate|missing)"
)
_WHAT_IF = (
    r"what if|switch|instead|alternative|compare|(an)?other (shipping )?(mode|method)|upgrade|downgrade|\bbest\b|"
    r"should (i|we) (use|ship|send|choose)"
)
_CHOOSE_MODE = (
    r"(which|what|best|right).{0,25}(mode|method|class)\b.{0,40}(best|choose|use|pick|recommend|should)|"
    r"best (shipping )?(mode|method)"
)
_PREDICT = r"predict|probabilit|chance|likel|how risky|risk (of|for)|will .{0,60}(late|delayed|on time)"
_LIST = (
    r"\b(which|list|show|find|top|riskiest|give me)\b.{0,50}\b(orders|shipments)\b|"
    r"(orders|shipments).{0,30}(need|require)s?.{0,20}(review|attention)"
)
_STATS = (
    r"how many|number of|count\b|total|rate|percent|share|compare|highest|lowest|\bmost\b|\bleast\b|worst|trend|volume|"
    r"reliab|perform|revenue|average"
)
_THIS_ORDER = r"\b(this|that|the) (order|shipment)\b|\bit\b"


def _match(text: str, patterns: Dict[str, str]) -> List[str]:
    return [name for name, pattern in patterns.items() if re.search(pattern, text)]


def _order_id(text: str) -> Optional[int]:
    found = re.search(r"(?:\b(?:order|shipment)\s*(?:id|number|no\.?)?\s*#?\s*|#)(\d+)\b", text.lower())
    return int(found.group(1)) if found else None


def _hour(text: str) -> Optional[int]:
    clock = re.search(r"\b(\d{1,2})(?::\d{2})?\s*(am|pm)\b", text)
    if clock and 1 <= int(clock.group(1)) <= 12:
        return int(clock.group(1)) % 12 + (12 if clock.group(2) == "pm" else 0)
    clock = re.search(r"\b([01]?\d|2[0-3]):[0-5]\d\b", text)
    if clock:
        return int(clock.group(1))
    windows = (
        (r"before noon|morning", 9), (r"after ?noon", 14), (r"\bnoon\b|midday", 12), (r"evening", 19), (r"\bnight\b", 2),
    )
    return next((hour for pattern, hour in windows if re.search(pattern, text)), None)


def _amount(text: str) -> Optional[float]:
    found = re.search(r"\$\s?(\d[\d,]*(?:\.\d+)?)", text)
    return (float(found.group(1).replace(",", "")) or None) if found else None


def plan(question: str, earlier: List[str], context_order_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Choose tool calls for a question. ``earlier`` holds previous questions, oldest first."""
    text = question.lower()
    modes, markets, segments = _match(text, MODES), _match(text, MARKETS), _match(text, SEGMENTS)
    filters: Dict[str, Any] = {}
    if len(modes) == 1:
        filters["shipping_mode"] = modes[0]
    if len(markets) == 1:
        filters["market"] = markets[0]
    if len(segments) == 1:
        filters["customer_segment"] = segments[0]

    def call(name: str, **args: Any) -> Dict[str, Any]:
        return {"name": name, "args": {k: v for k, v in args.items() if v is not None}}

    knowledge = call("search_knowledge_base", query=question)

    order_id = _order_id(text)
    if order_id is None and re.search(_THIS_ORDER, text):
        order_id = context_order_id or next((i for i in map(_order_id, reversed(earlier)) if i), None)
    if order_id is not None:
        tool = "compare_shipping_modes" if re.search(_WHAT_IF, text) else "get_shipment"
        return [call(tool, order_id=order_id)]

    if re.search(_CHOOSE_MODE, text) and not re.search(r"rate|delay|\blate\b", text):
        return [call("compare_shipping_modes", order_hour=_hour(text), market=filters.get("market")), knowledge]
    if re.search(_MODEL, text):
        return [knowledge]
    if re.search(_PREDICT, text) and len(modes) == 1:
        return [call("predict_delay_risk", **filters, order_hour=_hour(text), order_value=_amount(text))]
    if re.search(_LIST, text) and not re.search(r"how many", text):
        sort = "order_total_value" if re.search(r"valu|expensive|largest|biggest", text) else "order_date"
        return [call("find_shipments", min_probability=0.5, sort_by=sort, min_value=_amount(text), **filters)]
    if re.search(_STATS, text) and not re.search(r"\bwhy\b|explain|\bquote\b", text):
        return [_statistics_call(text, modes, markets, segments, filters)]
    return [knowledge]


def _statistics_call(
    text: str, modes: List[str], markets: List[str], segments: List[str], filters: Dict[str, Any]
) -> Dict[str, Any]:
    group = next((name for name, pattern in GROUPS if re.search(pattern, text)), None)
    if group is None:
        compared = (("shipping_mode", modes), ("market", markets), ("customer_segment", segments))
        group = next((name for name, found in compared if len(found) > 1), "none")
    args: Dict[str, Any] = {"group_by": group, **{k: v for k, v in filters.items() if k != group}}

    year = re.search(r"\b(201[5-8])\b", text)
    if year and group != "order_year":
        args["order_year"] = int(year.group(1))
    if group in ("year_month", "order_year", "order_hour", "order_dayofweek"):
        args.update(sort_by="group", limit=40)
    elif re.search(r"revenue|value", text):
        args["sort_by"] = "average_value" if re.search(r"average|mean\b|typical", text) else "total_value"
    elif re.search(r"how many|number of|volume|most (orders|popular|used)", text):
        args["sort_by"] = "orders"
    return {"name": "shipment_statistics", "args": args}


def _plain(text: str) -> str:
    """Turn the LaTeX used in the reports into readable text."""
    text = re.sub(r"\\(?:text|mathbf|mathrm|texttt)\{([^}]*)\}", r"\1", text)
    for pattern, replacement in (
        (r"\\(?:rightarrow|to)\b", "→"), (r"\\times\b", "×"), (r"\\approx\b", "≈"), (r"\\geq?\b", "≥"),
        (r"\\leq?\b", "≤"), (r"\\tau\b", "τ"), (r"\\in\b", "in"), (r"\\forall\b", "for all"), (r"\\%", "%"),
        (r"\\_", "_"), (r"\\([{}])", r"\1"),
    ):
        text = re.sub(pattern, replacement, text)
    # Only strip dollar signs that delimit maths, not those in front of amounts.
    return re.sub(r"\$\$?(?!\d[\d,.]*\s)([^$\n]+?)\$\$?", r"\1", text)


def _excerpt(question: str, passage: str, max_chars: int = 900) -> str:
    """The part of a passage that shares the most words with the question."""
    wanted = set(tokenize(question))

    def overlap(text: str) -> int:
        return len(wanted & set(tokenize(text)))

    blocks = [b.strip() for b in re.split(r"\n\s*\n", passage) if b.strip()]
    best = max(blocks, key=overlap)
    if len(best) <= max_chars or best.startswith("|"):
        return best
    items = re.split(r"\n(?=\s*(?:[-*]|\d+\.)\s)", best)
    if len(items) > 1:
        kept: List[int] = []
        for i in sorted(range(len(items)), key=lambda i: -overlap(items[i])):
            if not kept or sum(len(items[j]) for j in kept) + len(items[i]) <= max_chars:
                kept.append(i)
        return "\n".join(items[i] for i in sorted(kept))
    cut = best[:max_chars]
    return cut[: cut.rfind(". ") + 1] or f"{cut}…"


def _cite(source: Dict[str, Any]) -> str:
    """Append the citation, on its own line after a table so that the table still renders."""
    separator = "\n\n" if source["text"].rstrip().endswith("|") else " "
    return f"{source['text']}{separator}[{source['number']}]"


def compose(question: str, results: List[ToolMessage]) -> str:
    """Write an answer from tool results."""
    parts: List[str] = []
    for message in results:
        sources = message.artifact["sources"]
        if message.name != "search_knowledge_base":
            parts.append("\n\n".join(map(_cite, sources)) or str(message.content))
            continue
        shown = [s for s in sources if s["relevant"]][:1 if len(results) > 1 else 3]
        if not shown:
            continue
        parts.append("From the knowledge base:\n\n" + "\n\n".join(
            f"**{s['title']}** [{s['number']}]\n\n{_plain(_excerpt(question, s['text']))}" for s in shown
        ))
    return "\n\n".join(parts) or (
        "I could not find anything about that in the shipment data or the knowledge base. I can answer questions about "
        "historical delivery performance, individual orders, delay predictions and the project documents."
    )


class OfflineBrain:
    """Implements the agent's reasoning step without a language model."""

    def __init__(self, context_order_id: Optional[int] = None) -> None:
        self._context_order_id = context_order_id

    def respond(self, messages: List[BaseMessage], emit: Any) -> AIMessage:
        asked_at = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = str(messages[asked_at].content)
        results = [m for m in messages[asked_at:] if isinstance(m, ToolMessage)]
        if results:
            answer = compose(question, results)
            emit({"type": "token", "text": answer})
            return AIMessage(content=answer)

        earlier = [str(m.content) for m in messages[:asked_at] if isinstance(m, HumanMessage)]
        calls = plan(question, earlier, self._context_order_id)
        return AIMessage(content="", tool_calls=[{**c, "id": uuid4().hex, "type": "tool_call"} for c in calls])
