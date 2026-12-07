"""The copilot agent: a LangGraph loop of reasoning and tool use.

    START -> reason -> (tool calls?) -> act -> reason -> ... -> END

``reason`` is a chat model, or the rule-based planner when no model is available. Both see the
same messages and the same tools. If the chat model fails, the question is answered offline
and the response says so.
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Annotated, Any, Callable, Dict, List, Optional, Protocol, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from backend.app.ai import llm, prompts
from backend.app.ai.offline import OfflineBrain
from backend.app.ai.sql_guard import UnsafeQueryError
from backend.app.ai.tools import TOOLS, TOOLS_BY_NAME, ToolArtifact
from backend.app.core import config as settings
from backend.app.core.database import get_engine
from backend.app.schemas.copilot import AgentStep, ChatRequest, ChatResponse, DataReference

logger = logging.getLogger("logipredict.backend.agent")

Emit = Callable[[Dict[str, Any]], None]

CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
HISTORY_MESSAGES = 8
HISTORY_CHARACTERS = 3000

TOOL_LABELS = {
    "search_knowledge_base": "Searching the knowledge base",
    "shipment_statistics": "Calculating shipment statistics",
    "find_shipments": "Finding matching orders",
    "get_shipment": "Looking up the order",
    "predict_delay_risk": "Running the delay model",
    "compare_shipping_modes": "Comparing shipping modes",
    "run_sql": "Querying the database",
}


class Brain(Protocol):
    """The reasoning step: returns tool calls or a final answer."""

    def respond(self, messages: List[BaseMessage], emit: Emit) -> AIMessage: ...


class LLMBrain:
    """Reasoning by a tool-calling chat model, streamed token by token."""

    def __init__(self, model: BaseChatModel, context_order_id: Optional[int] = None) -> None:
        dialect = "SQLite" if get_engine().dialect.name == "sqlite" else "PostgreSQL"
        system = prompts.SYSTEM_PROMPT.format(dialect=dialect)
        if context_order_id is not None:
            system += "\n" + prompts.ORDER_CONTEXT.format(order_id=context_order_id)
        self._system = SystemMessage(system)
        self._model = model.bind_tools(TOOLS)

    def respond(self, messages: List[BaseMessage], emit: Emit) -> AIMessage:
        merged: Optional[AIMessageChunk] = None
        for chunk in self._model.stream([self._system, *messages]):
            merged = chunk if merged is None else merged + chunk
            text = str(chunk.text)
            if text:
                emit({"type": "token", "text": text})
        if merged is None:
            raise RuntimeError("The model returned an empty response.")
        return message_chunk_to_message(merged)


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    sources: List[Dict[str, Any]]
    steps: List[Dict[str, Any]]
    rounds: int


def _reason(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
    runtime = config["configurable"]
    return {"messages": [runtime["brain"].respond(state["messages"], runtime["emit"])]}


def _call_tool(call: Dict[str, Any]) -> tuple[str, ToolArtifact, bool, int]:
    """Run one tool. Returns its text, artifact, whether it succeeded, and milliseconds taken."""
    started = time.perf_counter()
    content, artifact, ok = "", ToolArtifact(), False
    tool = TOOLS_BY_NAME.get(call["name"])
    if tool is None:
        content = f"Error: there is no tool named {call['name']}."
    else:
        try:
            message = tool.invoke({"type": "tool_call", "id": call["id"], "name": call["name"], "args": call["args"]})
            content, artifact, ok = str(message.content), message.artifact, True
        except (UnsafeQueryError, ValidationError) as err:
            # Written for the model, which can correct the call and try again.
            content = f"Error: {err}"
        except Exception:
            logger.exception("Tool %s failed.", call["name"])
            content = "Error: the tool failed unexpectedly."
    return content, artifact, ok, int((time.perf_counter() - started) * 1000)


def _act(state: AgentState, config: RunnableConfig) -> Dict[str, Any]:
    """Run the requested tools in parallel and number their sources."""
    runtime = config["configurable"]
    emit: Emit = runtime["emit"]
    calls = state["messages"][-1].tool_calls
    for call in calls:
        emit({
            "type": "tool_start", "id": call["id"], "name": call["name"],
            "label": TOOL_LABELS.get(call["name"], call["name"]), "args": call["args"],
        })

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_call_tool, calls))

    sources, steps, messages = list(state["sources"]), list(state["steps"]), []
    numbers = {s["key"]: s["number"] for s in sources}
    rounds = state["rounds"] + 1
    for call, (content, artifact, ok, duration_ms) in zip(calls, outcomes):
        numbered = []
        for source in artifact.sources:
            entry = {**asdict(source), "number": numbers.setdefault(source.key, len(numbers) + 1)}
            numbered.append(entry)
            if entry["number"] > len(sources):
                sources.append(entry)
        if numbered:
            content = "\n\n".join(f"[{s['number']}] {s['title']}\n{s['text']}" for s in numbered)
        if rounds >= runtime["max_rounds"]:
            content += prompts.BUDGET_EXHAUSTED
        messages.append(ToolMessage(
            content=content,
            tool_call_id=call["id"],
            name=call["name"],
            status="success" if ok else "error",
            artifact={"sources": numbered},
        ))
        steps.append({
            "tool": call["name"], "label": TOOL_LABELS.get(call["name"], call["name"]), "args": call["args"],
            "ok": ok, "sources": len(numbered), "sql": artifact.sql, "duration_ms": duration_ms,
        })
        emit({"type": "tool_end", "id": call["id"], "ok": ok, "sources": len(numbered)})
    return {"messages": messages, "sources": sources, "steps": steps, "rounds": rounds}


def _next(state: AgentState, config: RunnableConfig) -> str:
    wants_tools = bool(getattr(state["messages"][-1], "tool_calls", None))
    return "act" if wants_tools and state["rounds"] < config["configurable"]["max_rounds"] else END


def build_graph() -> Any:
    """Compile the reason/act loop."""
    graph = StateGraph(AgentState)
    graph.add_node("reason", _reason)
    graph.add_node("act", _act)
    graph.add_edge(START, "reason")
    graph.add_conditional_edges("reason", _next, {"act": "act", END: END})
    graph.add_edge("act", "reason")
    return graph.compile()


GRAPH = build_graph()


def _conversation(request: ChatRequest) -> List[BaseMessage]:
    messages: List[BaseMessage] = []
    for turn in request.history[-HISTORY_MESSAGES:]:
        # Citation numbers restart with every question, so old ones would point at the wrong source.
        content = re.sub(rf"\s?{CITATION.pattern}", "", turn.content)[:HISTORY_CHARACTERS]
        if content.strip():
            messages.append(HumanMessage(content) if turn.role == "user" else AIMessage(content))
    while messages and not isinstance(messages[0], HumanMessage):
        messages.pop(0)
    return [*messages, HumanMessage(request.message)]


def _run(brain: Brain, request: ChatRequest, emit: Emit) -> Dict[str, Any]:
    rounds = settings.AGENT_MAX_TOOL_ROUNDS
    return GRAPH.invoke(
        {"messages": _conversation(request), "sources": [], "steps": [], "rounds": 0},
        config={"configurable": {"brain": brain, "emit": emit, "max_rounds": rounds}, "recursion_limit": 2 * rounds + 5},
    )


def _followups(request: ChatRequest, steps: List[Dict[str, Any]]) -> List[str]:
    used = {s["tool"]: s["args"] for s in steps if s["sources"]}
    options: List[str] = []
    if "get_shipment" in used:
        options += [
            f"What if order #{used['get_shipment']['order_id']} had used another shipping mode?",
            "When should I not trust the prediction?",
        ]
    if "compare_shipping_modes" in used or "predict_delay_risk" in used:
        options += ["What delivery date should I quote?", "When should I not trust the prediction?"]
    if "shipment_statistics" in used:
        if used["shipment_statistics"].get("group_by") != "shipping_mode":
            options.append("Compare delay rates by shipping mode")
        options += ["Why is every First Class order late?", "Show the monthly delay trend"]
    if "find_shipments" in used:
        options += ["What should I check before dispatching a high-value order?"]
    options += [
        "Which shipping mode should I use for an order placed at 3pm?",
        "What are the main limitations of the model?",
        "How many orders are late?",
    ]
    asked = {request.message.lower(), *(t.content.lower() for t in request.history if t.role == "user")}
    return [o for o in dict.fromkeys(options) if o.lower() not in asked][:3]


def _response(
    request: ChatRequest, state: Dict[str, Any], mode: str, model: Optional[str] = None, notice: Optional[str] = None
) -> ChatResponse:
    sources = {s["number"]: s for s in state["sources"]}

    def valid_citations(match: re.Match[str]) -> str:
        # Models also group citations, as in [1, 2]. Numbers without a source are dropped.
        kept = "".join(f"[{n}]" for n in re.findall(r"\d+", match.group(2)) if int(n) in sources)
        return match.group(1) + kept if kept else ""

    reply = re.sub(rf"([ 	]*)({CITATION.pattern})", valid_citations, str(state["messages"][-1].text)).strip()
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", reply)}
    return ChatResponse(
        reply=reply or "I could not finish an answer within the tool limit. Try a narrower question.",
        query_executed=next((s["sql"] for s in reversed(state["steps"]) if s["sql"]), None),
        data_references=[
            DataReference(number=n, title=s["title"], source_type=s["source_type"], content=s["content"], link=s["link"])
            for n, s in sources.items()
            if n in cited
        ],
        steps=[AgentStep(**s) for s in state["steps"]],
        suggested_followups=_followups(request, state["steps"]),
        mode=mode,
        model=model,
        notice=notice,
    )


def answer(request: ChatRequest, emit: Emit = lambda event: None) -> ChatResponse:
    """Answer a question, reporting progress through ``emit``."""
    selection = llm.select()
    if selection.is_offline:
        return _response(request, _run(OfflineBrain(request.context_order_id), request, emit), "offline")

    reason = ""
    for option in llm.candidates(selection):
        try:
            brain = LLMBrain(llm.build_chat_model(option), request.context_order_id)
            state = _run(brain, request, emit)
            return _response(request, state, "llm_agent", model=f"{option.label} · {option.model}")
        except InterruptedError:
            raise
        except Exception as err:
            logger.warning("%s %s failed: %s", option.label, option.model, err)
            llm.report_failure(option)
            reason = llm.explain_failure(err)
            emit({"type": "reset"})

    state = _run(OfflineBrain(request.context_order_id), request, emit)
    return _response(
        request, state, "offline_fallback", notice=f"{selection.label} {reason}, so this answer was produced in offline mode."
    )
