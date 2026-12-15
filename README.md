# Dental Scheduling Agent

A conversational agent that books dental appointments through the Cedar Ridge Scheduling API, exposed over
the `candidate-agent/1` evaluation protocol (`POST /evaluation-turn`).

## Layout
| File | Purpose |
|------|---------|
| `app/main.py` | Protocol endpoint: auth, per-run lock, idempotent replay, response shape |
| `app/agent.py` | System prompt + OpenAI tool-calling loop bounded by the 20s turn limit |
| `app/tools.py` | One typed tool per API operation, result enrichment, code-enforced guards |
| `app/dental_api.py` | Async HTTP connector with safe retry policy |
| `app/store.py` | SQLite run state and per-turn response cache |
| `scripts/simulate.py` | LLM-played patients that drive the endpoint and verify bookings |
| `tests/test_protocol.py` | Integration tests: protocol shape, concurrent-retry idempotency, bearer auth, no key echo |
| `tests/test_guards.py`, `tests/test_validation.py` | Offline tests of the code-enforced guards and patient-field validation |
| `render.yaml` | Render deployment (single always-on web service) |

## Run locally
```bash
cp .env.example .env   # fill in OPENAI_API_KEY, DENTAL_API_KEY, optional AGENT_BEARER_TOKEN
uv sync
uv run uvicorn app.main:app --port 8000
```

## Test
```bash
uv run pytest -q                          # integration tests (real OpenAI + sandbox API)
uv run python scripts/simulate.py         # 3 simulated patients end-to-end
uv run python scripts/simulate.py tooth_pain --url https://<public-host>
```

## Deploy (Render)
1. In Render: **New → Blueprint**, pick this GitHub repo. It reads `render.yaml`.
2. Enter the two secrets it asks for: `OPENAI_API_KEY` and `AGENT_BEARER_TOKEN` (generate one with `openssl rand -hex 32`).
3. After the deploy, `GET https://<service>.onrender.com/` returns `{"status":"ok"}`.
4. Free instances sleep after 15 idle minutes and take ~1 minute to wake, which breaks the 20s turn limit. Add a free
   uptime monitor (e.g. UptimeRobot, HTTP check every 5 minutes) on that health URL so it never sleeps.

Submit `https://<service>.onrender.com/evaluation-turn` plus the `AGENT_BEARER_TOKEN` value. Live deployment:
`https://dental-scheduling-agent.onrender.com/evaluation-turn`.

Local alternative: `tailscale funnel --bg 8000` exposes the local server at `https://<machine>.<tailnet>.ts.net`
(the machine must stay on).

## Configuration
| Env var | Default | Notes |
|---------|---------|-------|
| `OPENAI_API_KEY` | — | Required |
| `AGENT_MODEL` | `gpt-4.1` | Any Chat Completions model with tool calling |
| `AGENT_BEARER_TOKEN` | unset | When set, requests must send `Authorization: Bearer <token>` |
| `AGENT_DB_PATH` | `agent_state.db` | SQLite state file (on Render it's reset by redeploys; turns rebuild from `input.history`) |
| `DENTAL_API_BASE_URL` / `DENTAL_API_KEY` | — | Only used by local scripts/tests; evaluation requests carry their own run-scoped credentials |
