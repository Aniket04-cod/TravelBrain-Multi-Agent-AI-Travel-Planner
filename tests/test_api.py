"""HTTP-level tests for the planning endpoints, with the graph stubbed out."""

import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from src.config import settings

RESULT = {
    "thread_id": "t-1",
    "answer": "PLAN",
    "flight_results": "",
    "hotel_results": "",
    "weather_results": "",
    "itinerary": "",
    "llm_calls": 4,
    "trip": {"destination": "Rome"},
    "critique": {"passed": True, "score": 1.0, "checks": []},
    "revisions": 0,
    "agent_errors": [],
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(settings, "CHECKPOINTER", "memory")
    return TestClient(app_module.app)


def parse_sse(body: str) -> list[dict]:
    events = []

    for block in body.strip().split("\n\n"):
        data = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if data:
            events.append(json.loads("".join(data)))

    return events


def test_travel_returns_critique_and_trip(client, monkeypatch):
    monkeypatch.setattr(app_module, "run_travel_agent", lambda **kwargs: RESULT)

    body = client.post("/api/travel", json={"message": "3 days in Rome"}).json()

    assert body["success"] is True
    assert body["critique"]["passed"] is True
    assert body["trip"]["destination"] == "Rome"


def test_stream_emits_node_events_then_result(client, monkeypatch):
    def fake_stream(message, thread_id):
        yield {"type": "start", "thread_id": "t-1"}
        yield {"type": "node", "node": "intake_agent", "summary": "Rome · 3d"}
        yield {"type": "node", "node": "critic_agent", "next": "finalize"}
        yield {"type": "result", **RESULT}

    monkeypatch.setattr(app_module, "stream_travel_agent", fake_stream)

    response = client.post("/api/travel/stream", json={"message": "3 days in Rome"})

    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e["type"] for e in events] == ["start", "node", "node", "result"]
    assert events[-1]["answer"] == "PLAN"


def test_stream_reports_graph_errors_as_an_event(client, monkeypatch):
    def broken(message, thread_id):
        yield {"type": "start", "thread_id": "t-1"}
        raise RuntimeError("groq 500")

    monkeypatch.setattr(app_module, "stream_travel_agent", broken)

    events = parse_sse(client.post("/api/travel/stream", json={"message": "x"}).text)

    assert events[-1] == {"type": "error", "error": "groq 500"}


def test_stream_missing_key_is_428(client, monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)

    response = client.post("/api/travel/stream", json={"message": "3 days in Rome"})

    assert response.status_code == 428
    assert response.json()["missing"] == ["GROQ_API_KEY"]


def test_stream_rejects_empty_message(client):
    assert client.post("/api/travel/stream", json={"message": "  "}).status_code == 400
