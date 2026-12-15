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
| `tests/test_protocol.py` | Integration tests: protocol shape, concurrent-retry idempotency, bearer auth |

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

## Expose over HTTPS
```bash
tailscale funnel --bg 8000                # https://<machine>.<tailnet>.ts.net
tailscale funnel --https=443 off          # disable
```
Submit `https://<host>/evaluation-turn` plus the `AGENT_BEARER_TOKEN` value.

## Configuration
| Env var | Default | Notes |
|---------|---------|-------|
| `OPENAI_API_KEY` | — | Required |
| `AGENT_MODEL` | `gpt-4.1` | Any Chat Completions model with tool calling |
| `AGENT_BEARER_TOKEN` | unset | When set, requests must send `Authorization: Bearer <token>` |
| `AGENT_DB_PATH` | `agent_state.db` | SQLite state file |
| `DENTAL_API_BASE_URL` / `DENTAL_API_KEY` | — | Only used by local scripts/tests; evaluation requests carry their own run-scoped credentials |
