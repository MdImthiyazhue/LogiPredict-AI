"""Agent behaviour with a scripted model, a stub OpenAI server, and no model at all."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from backend.app.ai import llm
from backend.app.ai.agent import answer
from backend.app.ai.offline import plan
from backend.app.core import config
from backend.app.schemas.copilot import ChatMessage, ChatRequest


class ScriptedModel(BaseChatModel):
    """Returns prepared turns. A turn is text, a list of (tool, args), or an exception."""

    turns: List[Any]
    seen: List[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        self.seen.append(messages)
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            for word in turn.split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=f"{word} "))
            return
        yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[
            {"name": name, "args": json.dumps(args), "id": f"call-{len(self.seen)}-{i}", "index": i}
            for i, (name, args) in enumerate(turn)
        ]))


@pytest.fixture
def scripted(monkeypatch):
    def install(*turns: Any) -> ScriptedModel:
        model = ScriptedModel(turns=list(turns), seen=[])
        monkeypatch.setattr(llm, "_failed_at", {})
        monkeypatch.setattr(llm, "select", lambda: llm.Selection("openai", "scripted", "Scripted", "test"))
        monkeypatch.setattr(llm, "build_chat_model", lambda selection: model)
        return model

    return install


def ask(message: str, **kwargs: Any):
    events: List[Dict[str, Any]] = []
    response = answer(ChatRequest(message=message, **kwargs), events.append)
    return response, events


def test_llm_uses_tools_and_cites_sources(scripted):
    model = scripted(
        [("shipment_statistics", {"group_by": "shipping_mode"}), ("get_shipment", {"order_id": 5521})],
        "First Class is always late [1]. Unsupported claim [9].",
    )
    response, events = ask("Which mode is worst?")

    assert response.mode == "llm_agent"
    assert response.reply == "First Class is always late [1]. Unsupported claim."
    assert [r.number for r in response.data_references] == [1]
    assert [s.tool for s in response.steps] == ["shipment_statistics", "get_shipment"]
    assert [e["type"] for e in events][:4] == ["tool_start", "tool_start", "tool_end", "tool_end"]

    first, second = model.seen
    assert isinstance(first[0], SystemMessage) and "SQLite" in first[0].content
    results = [m for m in second if isinstance(m, ToolMessage)]
    assert results[0].content.startswith("[1] ") and "100.0%" in results[0].content
    assert results[1].content.startswith("[2] Order #5521")


def test_grouped_citations_are_understood(scripted):
    scripted([("shipment_statistics", {}), ("get_shipment", {"order_id": 5521})], "Both agree [1, 2, 7].")
    response, _ = ask("Compare")
    assert response.reply == "Both agree [1][2]."
    assert [r.number for r in response.data_references] == [1, 2]


def test_backup_model_answers_and_is_preferred_for_a_while(scripted, monkeypatch):
    class Overloaded(Exception):
        status_code = 503

    scripted(Overloaded(), "From the backup.", "Still the backup.")
    monkeypatch.setattr(config, "LLM_BACKUP_MODEL", "spare")
    for expected in ("From the backup.", "Still the backup."):
        response, _ = ask("Hello")
        assert (response.mode, response.model, response.reply) == ("llm_agent", "Scripted · spare", expected)


@pytest.mark.parametrize(("code", "reason"), [(401, "rejected the API key"), (429, "usage limit"), (503, "overloaded")])
def test_failure_reasons(code, reason):
    err = Exception("details")
    err.status_code = code
    assert reason in llm.explain_failure(err)


def test_mode_comparison_resolves_the_cutoff():
    from backend.app.ai.tools import compare_shipping_modes

    assert "Fastest: Same Day (0 day(s))" in compare_shipping_modes.invoke({"order_hour": 9})
    assert "Fastest: Same Day (1 day(s))" in compare_shipping_modes.invoke({"order_hour": 15})


def test_same_evidence_keeps_its_number(scripted):
    scripted([("get_shipment", {"order_id": 5521})], [("get_shipment", {"order_id": 5521})], "Done [1].")
    response, _ = ask("Tell me about order 5521")
    assert len(response.steps) == 2 and len(response.data_references) == 1


def test_model_can_recover_from_bad_calls(scripted):
    model = scripted(
        [("run_sql", {"query": "DROP TABLE shipment_scores"}), ("get_shipment", {"order_id": "abc"}), ("no_such_tool", {})],
        [("run_sql", {"query": "SELECT count(*) AS n FROM shipments_features"})],
        "There are 62,894 orders [1].",
    )
    response, _ = ask("How many orders?")
    errors = [m.content for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert all(e.startswith("Error:") for e in errors) and len(errors) == 3
    assert [s.ok for s in response.steps] == [False, False, False, True]
    assert "COUNT(*)" in response.query_executed.upper()


def test_tool_use_is_bounded(scripted):
    looping = [[("shipment_statistics", {})] for _ in range(config.AGENT_MAX_TOOL_ROUNDS + 3)]
    model = scripted(*looping)
    response, _ = ask("Loop forever")
    assert len(response.steps) == config.AGENT_MAX_TOOL_ROUNDS
    assert "tool limit" in response.reply
    assert "No more tool calls" in model.seen[-1][-1].content


def test_model_failure_falls_back_and_says_so(scripted):
    scripted(RuntimeError("secret-key-123 rejected"))
    response, events = ask("How many shipments are there?")
    assert response.mode == "offline_fallback"
    assert "62,894" in response.reply
    assert "RuntimeError" in response.notice and "secret-key-123" not in response.model_dump_json()
    assert events[0] == {"type": "reset"}


def test_history_is_cleaned_before_it_reaches_the_model(scripted):
    model = scripted("Hello.")
    ask("And then?", history=[
        ChatMessage(role="assistant", content="Welcome"),
        ChatMessage(role="user", content="How many?"),
        ChatMessage(role="assistant", content="62,894 [1]"),
    ])
    assert [m.content for m in model.seen[0][1:]] == ["How many?", "62,894", "And then?"]


# ---------------------------------------------------------------- real client, stub server


class _StubOpenAI(BaseHTTPRequestHandler):
    requests: List[Dict[str, Any]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        if len(self.requests) == 1:
            call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_shipment", "arguments": '{"order_id": 5521}'}}
            deltas = [({"role": "assistant", "tool_calls": [call]}, None), ({}, "tool_calls")]
        else:
            deltas = [({"role": "assistant", "content": "Order 5521 "}, None), ({"content": "arrived on time [1]."}, None), ({}, "stop")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delta, finish in deltas:
            chunk = {
                "id": "stub", "object": "chat.completion.chunk", "created": 0, "model": "stub",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def test_openai_client_end_to_end(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _StubOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _StubOpenAI.requests = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "LLM_MODEL", "stub-model")
    monkeypatch.setattr(config, "OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    llm._build.cache_clear()
    try:
        response, events = ask("What happened to order 5521?")
    finally:
        server.shutdown()
        llm._build.cache_clear()

    assert response.notice is None
    assert response.mode == "llm_agent" and response.model == "OpenAI · stub-model"
    assert response.reply == "Order 5521 arrived on time [1]."
    assert [e["text"] for e in events if e["type"] == "token"] == ["Order 5521 ", "arrived on time [1]."]
    assert {t["function"]["name"] for t in _StubOpenAI.requests[0]["tools"]} >= {"run_sql", "search_knowledge_base"}
    assert _StubOpenAI.requests[1]["messages"][-1]["role"] == "tool"


class _StubResponsesAPI(_StubOpenAI):
    """The subset of the OpenAI Responses API used by a tool-calling turn and an answer."""

    requests: List[Dict[str, Any]] = []

    def do_POST(self) -> None:
        self.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        turn = len(self.requests)
        base = {
            "id": f"resp_{turn}", "object": "response", "created_at": 0, "model": "stub", "output": [], "tools": [],
            "parallel_tool_calls": True, "tool_choice": "auto", "status": "in_progress",
        }
        if turn == 1:
            item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_shipment", "arguments": "", "status": "in_progress"}
            done = {**item, "arguments": '{"order_id": 5521}', "status": "completed"}
            middle = [
                {"type": "response.output_item.added", "output_index": 0, "item": item},
                {"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_1", "delta": done["arguments"]},
                {"type": "response.output_item.done", "output_index": 0, "item": done},
            ]
        else:
            part = {"type": "output_text", "text": "", "annotations": []}
            item = {"type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": []}
            text = "Order 5521 arrived on time [1]."
            done = {**item, "status": "completed", "content": [{**part, "text": text}]}
            where = {"output_index": 0, "item_id": "msg_1", "content_index": 0}
            middle = [
                {"type": "response.output_item.added", "output_index": 0, "item": item},
                {"type": "response.content_part.added", **where, "part": part},
                {"type": "response.output_text.delta", **where, "delta": text, "logprobs": []},
                {"type": "response.output_text.done", **where, "text": text, "logprobs": []},
                {"type": "response.output_item.done", "output_index": 0, "item": done},
            ]
        events = [
            {"type": "response.created", "response": base}, *middle,
            {"type": "response.completed", "response": {**base, "status": "completed", "output": [done]}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for number, event in enumerate(events):
            data = json.dumps({**event, "sequence_number": number})
            self.wfile.write(f"event: {event['type']}\ndata: {data}\n\n".encode())


def test_openai_responses_api_end_to_end(monkeypatch):
    from langchain_openai import ChatOpenAI

    server = HTTPServer(("127.0.0.1", 0), _StubResponsesAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _StubResponsesAPI.requests = []
    model = ChatOpenAI(
        model="stub", api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}/v1", use_responses_api=True, max_retries=0
    )
    monkeypatch.setattr(llm, "select", lambda: llm.Selection("openai", "stub", "OpenAI", "test"))
    monkeypatch.setattr(llm, "build_chat_model", lambda selection: model)
    try:
        response, _ = ask("What happened to order 5521?")
    finally:
        server.shutdown()

    assert response.notice is None
    assert response.reply == "Order 5521 arrived on time [1]."
    assert [r.title for r in response.data_references] == ["Order #5521"]
    assert any(item.get("type") == "function_call_output" for item in _StubResponsesAPI.requests[1]["input"])


def test_openai_endpoint_choice(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for base_url, responses in (("", True), ("http://localhost:1234/v1", False)):
        monkeypatch.setattr(config, "OPENAI_BASE_URL", base_url)
        llm._build.cache_clear()
        assert llm._build("openai", "some-model").use_responses_api is responses
    llm._build.cache_clear()


# ---------------------------------------------------------------- provider selection


def test_provider_selection(monkeypatch):
    for provider in llm.PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    monkeypatch.setattr(llm, "_ollama_models", lambda: [])

    monkeypatch.setattr(config, "LLM_PROVIDER", "auto")
    assert llm.select().is_offline
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert llm.select().provider == "groq"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert llm.select().provider == "anthropic"

    monkeypatch.setattr(config, "LLM_PROVIDER", "google")
    assert "GOOGLE_API_KEY is not set" in llm.select().reason
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert llm.select().is_offline
    monkeypatch.setattr(llm, "_ollama_models", lambda: ["qwen3:4b"])
    assert llm.select().model == "qwen3:4b"


@pytest.mark.parametrize("provider", [*llm.PROVIDERS, "ollama"])
def test_every_provider_can_be_constructed_with_tools(monkeypatch, provider):
    from backend.app.ai.tools import TOOLS

    if provider in llm.PROVIDERS:
        monkeypatch.setenv(llm.PROVIDERS[provider].key_env, "test-key")
    llm._build.cache_clear()
    model = llm._build(provider, "some-model")
    assert model.bind_tools(TOOLS)
    llm._build.cache_clear()


# ---------------------------------------------------------------- offline planner


@pytest.mark.parametrize(
    ("question", "tool", "args"),
    [
        ("How many shipments are in the dataset?", "shipment_statistics", {"group_by": "none"}),
        ("Which shipping mode has the highest delay rate?", "shipment_statistics", {"group_by": "shipping_mode"}),
        ("Compare delay rates across markets in 2017", "shipment_statistics", {"group_by": "market", "order_year": 2017}),
        ("Show the monthly delay trend for Europe", "shipment_statistics", {"group_by": "year_month", "market": "Europe"}),
        ("Which countries have the highest average order value?", "shipment_statistics", {"sort_by": "average_value"}),
        ("What happened to order #5521?", "get_shipment", {"order_id": 5521}),
        ("What if order 5521 had used another shipping mode?", "compare_shipping_modes", {"order_id": 5521}),
        ("Which shipping mode should I use at 3pm?", "compare_shipping_modes", {"order_hour": 15}),
        ("Chance that a First Class order to LATAM is late?", "predict_delay_risk", {"shipping_mode": "First Class", "market": "LATAM"}),
        ("List the most valuable risky shipments", "find_shipments", {"sort_by": "order_total_value"}),
        ("Why is every First Class order late?", "search_knowledge_base", {}),
        ("What is the recall of the model?", "search_knowledge_base", {}),
    ],
)
def test_offline_planner(question, tool, args):
    call = plan(question, [])[0]
    assert call["name"] == tool
    assert args.items() <= call["args"].items()


def test_offline_planner_resolves_this_order():
    assert plan("Why is this order risky?", [], context_order_id=42)[0]["args"] == {"order_id": 42}
    assert plan("What if it was upgraded?", ["What happened to order 77?"])[0] == {
        "name": "compare_shipping_modes", "args": {"order_id": 77},
    }


def test_offline_answers_are_cited():
    response, events = ask("Which shipping mode has the highest delay rate?")
    assert response.mode == "offline" and response.model is None
    assert "First Class | 9,601 | 9,601 | 100.0%" in response.reply
    assert response.data_references[0].source_type == "database"
    assert events[-1]["type"] == "token"


def test_unknown_order_is_reported():
    response, _ = ask("What happened to order 99999999?")
    assert "not in the database" in response.reply and response.data_references == []
