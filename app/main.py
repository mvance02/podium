"""HTTP endpoint implementing the candidate-agent/1 evaluation protocol.

POST /evaluation-turn accepts one patient message, advances that run's
conversation, and returns the agent's reply. Repeated (run_id, turn_id)
requests replay the stored response; a per-run lock serializes concurrent
retries so a retry can never trigger a second booking.
"""

import asyncio
import logging
import os
import secrets
from collections import defaultdict
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

load_dotenv()

from app import store  # noqa: E402
from app.agent import history_to_messages, build_system_prompt, run_turn  # noqa: E402
from app.dental_api import DentalClient  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
for noisy in ("httpx", "httpx2"):
    logging.getLogger(noisy).setLevel(logging.WARNING)  # keep request lines (and anything sensitive) out of logs
logger = logging.getLogger("main")

PROTOCOL_VERSION = "candidate-agent/1"
AGENT_BEARER_TOKEN = os.environ.get("AGENT_BEARER_TOKEN")
DB_PATH = os.environ.get("AGENT_DB_PATH", "agent_state.db")
FALLBACK_MESSAGE = "I'm sorry, I ran into a problem on my end. Could you repeat that last message?"

app = FastAPI(title="Dental Scheduling Agent")
_db = store.connect(DB_PATH)
_run_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


class HistoryItem(BaseModel):
    role: str
    content: str


class TurnInput(BaseModel):
    message: str
    history: list[HistoryItem] = []


class DentalResource(BaseModel):
    base_url: str
    api_key: str
    docs_url: str | None = None


class Resources(BaseModel):
    dental_api: DentalResource


class TurnRequest(BaseModel):
    protocol_version: str
    run_id: str
    turn_id: str
    turn_number: int | None = None
    input: TurnInput
    resources: Resources


class TurnOutput(BaseModel):
    message: str


class TurnResponse(BaseModel):
    protocol_version: str
    run_id: str
    turn_id: str
    output: TurnOutput
    status: Literal["continue", "complete"]


@app.get("/")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def require_auth(authorization: str | None = Header(default=None)) -> None:
    """Runs before body validation so unauthenticated callers get 401, not schema errors."""
    if not AGENT_BEARER_TOKEN:
        return
    expected = f"Bearer {AGENT_BEARER_TOKEN}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Invalid bearer token")


@app.post("/evaluation-turn", dependencies=[Depends(require_auth)])
async def evaluation_turn(turn: TurnRequest) -> TurnResponse:
    async with _run_locks[turn.run_id]:
        cached = store.load_turn_response(_db, turn.run_id, turn.turn_id)
        if cached is not None:
            logger.info("run=%s turn=%s replaying cached response", turn.run_id, turn.turn_id)
            return TurnResponse(**cached)

        run = store.load_run(_db, turn.run_id) or store.RunState(run_id=turn.run_id)
        client = DentalClient(turn.resources.dental_api.base_url, turn.resources.dental_api.api_key)
        try:
            if not run.messages and turn.input.history:
                # Lost server state: rebuild from visible history so the conversation can continue.
                run.messages = [{"role": "system", "content": await build_system_prompt(client)}]
                run.messages += history_to_messages([h.model_dump() for h in turn.input.history])
            message, complete = await run_turn(run, turn.input.message, client)
        except Exception:
            # Don't cache failures: a retry of this turn should get a real attempt.
            logger.exception("run=%s turn=%s agent failure", turn.run_id, turn.turn_id)
            return _response(turn, FALLBACK_MESSAGE, complete=False)
        finally:
            await client.aclose()

        response = _response(turn, message, complete)
        store.save_turn(_db, run, turn.turn_id, response.model_dump())
        logger.info("run=%s turn=%s status=%s", turn.run_id, turn.turn_number, response.status)
        return response


def _response(turn: TurnRequest, message: str, complete: bool) -> TurnResponse:
    return TurnResponse(
        protocol_version=PROTOCOL_VERSION,
        run_id=turn.run_id,
        turn_id=turn.turn_id,
        output=TurnOutput(message=message),
        status="complete" if complete else "continue",
    )
