"""Integration tests for the evaluation protocol (real OpenAI + real sandbox API)."""

import asyncio
import os
import uuid

import httpx
import pytest
from dotenv import load_dotenv

load_dotenv()
os.environ["AGENT_DB_PATH"] = f"/tmp/agent_test_{uuid.uuid4().hex}.db"

from app import main, store  # noqa: E402


def _turn(run_id: str, turn_id: str, message: str) -> dict:
    return {
        "protocol_version": "candidate-agent/1", "run_id": run_id, "turn_id": turn_id, "turn_number": 1,
        "input": {"message": message, "history": []},
        "resources": {"dental_api": {"base_url": os.environ["DENTAL_API_BASE_URL"], "api_key": os.environ["DENTAL_API_KEY"]}},
    }


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=main.app)
    token = os.environ.get("AGENT_BEARER_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers, timeout=30) as c:
        yield c


async def test_turn_echoes_ids_and_returns_message(client: httpx.AsyncClient) -> None:
    request = _turn(f"run-{uuid.uuid4()}", "t1", "Hi, I need a cleaning.")
    response = await client.post("/evaluation-turn", json=request)
    body = response.json()
    assert response.status_code == 200
    assert (body["protocol_version"], body["run_id"], body["turn_id"]) == ("candidate-agent/1", request["run_id"], "t1")
    assert body["status"] in {"continue", "complete"}
    assert body["output"]["message"].strip()
    assert os.environ["DENTAL_API_KEY"] not in response.text


async def test_concurrent_retries_of_same_turn_run_agent_once(client: httpx.AsyncClient) -> None:
    run_id = f"run-{uuid.uuid4()}"
    request = _turn(run_id, "t1", "Hi, I need a cleaning.")
    first, second = await asyncio.gather(
        client.post("/evaluation-turn", json=request), client.post("/evaluation-turn", json=request)
    )
    assert first.json() == second.json()
    replay = await client.post("/evaluation-turn", json=request)
    assert replay.json() == first.json()
    run = store.load_run(main._db, run_id)
    assert run is not None
    assert sum(1 for m in run.messages if m["role"] == "user") == 1  # the patient message was processed once


async def test_bearer_token_enforced_when_configured(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "AGENT_BEARER_TOKEN", "secret-token")
    request = _turn(f"run-{uuid.uuid4()}", "t1", "Hello")
    assert (await client.post("/evaluation-turn", json=request)).status_code == 401
    ok = await client.post("/evaluation-turn", json=request, headers={"Authorization": "Bearer secret-token"})
    assert ok.status_code == 200


async def test_invalid_request_does_not_echo_api_key(client: httpx.AsyncClient) -> None:
    request = _turn(f"run-{uuid.uuid4()}", "t1", "Hello")
    del request["protocol_version"]
    request["resources"]["dental_api"]["api_key"] = "cand_SHOULD_NOT_ECHO"
    response = await client.post("/evaluation-turn", json=request)
    assert response.status_code == 422
    assert "cand_SHOULD_NOT_ECHO" not in response.text


async def test_no_redirect_or_public_docs(client: httpx.AsyncClient) -> None:
    assert (await client.post("/evaluation-turn/", json={})).status_code == 404
    assert (await client.get("/docs")).status_code == 404
    assert (await client.get("/openapi.json")).status_code == 404


async def test_oversized_message_is_declined_without_reaching_the_model(client: httpx.AsyncClient) -> None:
    run_id = f"run-{uuid.uuid4()}"
    response = await client.post("/evaluation-turn", json=_turn(run_id, "t1", "x" * (main.MAX_PATIENT_MESSAGE_CHARS + 1)))
    assert response.status_code == 200
    assert response.json()["output"]["message"] == main.TOO_LONG_MESSAGE
    assert store.load_run(main._db, run_id) is None
