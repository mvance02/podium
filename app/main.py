"""HTTP endpoint implementing the candidate-agent/1 evaluation protocol.

POST /evaluation-turn accepts one patient message, advances that run's
conversation, and returns the agent's reply. Repeated (run_id, turn_id)
requests replay the stored response; a per-run lock serializes concurrent
retries so a retry can never trigger a second booking. Each turn is capped at
TURN_HARD_LIMIT_SECONDS so the protocol's 20s limit holds even if OpenAI or the
Scheduling API stalls.
"""

import asyncio
import logging
import os
import secrets
from collections import defaultdict
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()

from app import store  # noqa: E402
from app.agent import build_system_prompt, history_to_messages, run_turn, start_patient_turn  # noqa: E402
from app.dental_api import DentalClient  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
for noisy in ("httpx", "httpx2"):
    logging.getLogger(noisy).setLevel(logging.WARNING)  # keep request lines (and anything sensitive) out of logs
logger = logging.getLogger("main")

PROTOCOL_VERSION = "candidate-agent/1"
AGENT_BEARER_TOKEN = os.environ.get("AGENT_BEARER_TOKEN")
DB_PATH = os.environ.get("AGENT_DB_PATH", "agent_state.db")
FALLBACK_MESSAGE = "I'm sorry, I ran into a problem on my end. Could you repeat that last message?"
TIMEOUT_MESSAGE = "I'm sorry, that took longer than expected on my end. Could you send that last message again?"
TURN_HARD_LIMIT_SECONDS = 17.5  # protocol limit is 20s; leaves room for network transit
MAX_PATIENT_MESSAGE_CHARS = 4000  # far beyond any real text message; stops oversized input reaching the model
TOO_LONG_MESSAGE = ("That message is longer than I can handle. Could you send just the key details "
                    "(what you need and when) in a shorter message?")

# No slash redirects (protocol forbids redirects) and no public schema/docs pages.
app = FastAPI(title="Dental Scheduling Agent", redirect_slashes=False, docs_url=None, redoc_url=None, openapi_url=None)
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


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Report which fields are wrong without echoing the body (it carries the run's API key)."""
    details = [{"loc": list(err.get("loc", [])), "msg": err.get("msg", "")} for err in exc.errors()]
    logger.warning("invalid request to %s: %s", request.url.path, details)
    return JSONResponse(status_code=422, content={"error": {"code": "INVALID_REQUEST", "details": details}})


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

        if len(turn.input.message) > MAX_PATIENT_MESSAGE_CHARS:
            # Not stored or sent to the model; the same request always gets the same answer, so no caching needed.
            logger.warning("run=%s turn=%s message too long (%d chars)", turn.run_id, turn.turn_id, len(turn.input.message))
            return _response(turn, TOO_LONG_MESSAGE, complete=False)

        run = store.load_run(_db, turn.run_id) or store.RunState(run_id=turn.run_id)
        client = DentalClient(turn.resources.dental_api.base_url, turn.resources.dental_api.api_key)
        try:
            message, complete = await asyncio.wait_for(_advance(run, turn, client), timeout=TURN_HARD_LIMIT_SECONDS)
        except TimeoutError:
            # Not cached: work up to the last checkpoint is saved, and a retry of this turn resumes from it.
            logger.warning("run=%s turn=%s hit the %.1fs turn limit", turn.run_id, turn.turn_id, TURN_HARD_LIMIT_SECONDS)
            return _response(turn, TIMEOUT_MESSAGE, complete=False)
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


async def _advance(run: store.RunState, turn: TurnRequest, client: DentalClient) -> tuple[str, bool]:
    if not run.messages:
        # New run, or lost server state: start from the system prompt plus whatever visible history the evaluator sent.
        run.messages = [{"role": "system", "content": await build_system_prompt(client)}]
        run.messages += history_to_messages([h.model_dump() for h in turn.input.history])
    if run.facts.get("active_turn_id") != turn.turn_id:
        # A retry of a turn that failed after a checkpoint already has this message; don't add it twice.
        start_patient_turn(run, turn.turn_id, turn.input.message)
    return await run_turn(run, client, lambda checkpoint: store.save_run(_db, checkpoint))


def _response(turn: TurnRequest, message: str, complete: bool) -> TurnResponse:
    return TurnResponse(
        protocol_version=PROTOCOL_VERSION,
        run_id=turn.run_id,
        turn_id=turn.turn_id,
        output=TurnOutput(message=message),
        status="complete" if complete else "continue",
    )
