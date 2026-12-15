# Notes & Decisions

## Requirements summary
Agent books a dental appointment via conversation against a real, deliberately imperfect API, exposed through the
`candidate-agent/1` HTTP protocol. Scored on API sequencing, recovery, gathering exactly the needed info, conversation
quality, final state (service/provider/time/price), and endpoint safety (state, idempotency, key handling).

## API flow discovered (from /docs.md + /openapi.json + live probing)
practice/services/payers → POST /patients (new|returning; no lookup endpoint) → POST /patients/{id}/insurance
(active | invalid_member | not_accepted | PAYER_UNKNOWN, or self_pay) → GET /availability (UTC, paginated) →
POST /holds (5 min, one per patient) → POST /appointments (idempotent per hold_id). FAQs via GET /faqs?q=.

## Assumptions (ambiguities resolved)
- Returning patients are still registered via POST /patients with `status: returning` (no search endpoint exists).
- "Mornings" = before 12:00 PM practice-local (America/Denver).
- Policy questions must be answered from the FAQ endpoint only; no relevant result → say so, suggest calling.
- Pain/new problem → Emergency Exam (D9110); treatment codes only if already recommended (per service descriptions).

## Architecture & stack
- Python 3.12, FastAPI, OpenAI Chat Completions function calling (`gpt-4.1`), SQLite, uv.
- One typed tool per endpoint instead of a generic "call any endpoint" tool: narrower surface for prompt
  injection, schema-validated args, and code-level guards.
- Practice/services/payers prefetched once per run into the system prompt → model maps "a cleaning"/"Delta" to codes
  without extra calls (3 API calls of the run budget).
- Tool results enriched for the model: UTC → Denver local strings, cents → dollar strings (no LLM date/currency math).

## Decisions & tradeoffs
- **Errors returned to the model, not raised**: the API's error envelope is designed to be read; the model fixes
  fields, re-searches on SLOT_TAKEN/HOLD_EXPIRED, offers self-pay on invalid/not-accepted insurance.
- **Retry policy in code**: timeouts/5xx retried for idempotent calls; POST /patients never auto-retried
  (duplicate patient risk); POST /appointments retried safely (idempotent per hold_id).
- **Code-enforced guards** (don't trust the model): one patient registration per run; look up / cancel only
  appointments this run booked; any patient-scoped call must use this run's registered patient_id; registration
  only after the patient confirms a read-back in a later message; booking only after the patient replies to the
  held-slot summary; no free-text appointment notes; max 3 availability searches per patient message; the final
  confirmation must state the amount owed computed in code from the appointment (copay, else self-pay price), and a
  reply may not call availability "all"/"complete" while unread pages exist — a draft that breaks either is
  rewritten once (`agent.reply_correction`); patient messages over 4,000 chars are declined before the model sees
  them; the prompt's clock is refreshed on every patient message.
- **Patient data is never "corrected"**: manual testing showed the model silently turning DOB `203-06-03` into
  `2003-06-03`. Fix: prompt forbids changing digits, details are read back before registration (no update endpoint
  exists), and phone/DOB/email are validated locally against the documented formats so bad values never reach the API.
- **Honest limits**: the agent states plainly when no slots exist and never promises follow-ups it can't perform.
- **Idempotency**: response cached per (run_id, turn_id); per-run asyncio lock serializes concurrent retries; failures
  are not cached so a retry gets a real attempt. Tested with concurrent duplicate requests.
- **20s limit**: hard 17.5s cap per turn (`asyncio.wait_for`) plus a 14s soft budget that forces a text reply
  (tool_choice=none); `max_tokens` 700; API calls 5s timeout × 2 attempts. State is checkpointed after every tool
  batch, so a timed-out or failed turn keeps the patient/booking it created and a retry of that turn resumes.
  Observed turns: 1–8s; the red-team's "list every slot" request went from 20.6s to 11.6s.
- **Prompt injection**: patient text (including the name field) is data; prices only from the API. The prompt
  states this, and the code guards above make the important parts independent of whether the model complies.
- **State**: full message list (incl. tool calls the evaluator's visible history lacks) persisted in SQLite; if lost,
  rebuilt from `input.history`.
- **Secrets**: keys in gitignored `.env`; run-scoped key in memory only, HTTP client logging silenced; bearer token
  checked before body validation (401 not 422 for unauthenticated callers). Malformed requests get a 422 that names
  the bad fields without echoing the body (FastAPI's default echoed the API key). No slash redirects, no /docs.
- **Hosting**: Render free web service (`render.yaml`) at https://dental-scheduling-agent.onrender.com, so grading
  doesn't depend on a laptop. Free instances sleep after 15 idle minutes and take ~1 minute to wake (over the 20s
  limit), so an UptimeRobot HTTP check on `GET /` every 5 minutes keeps it awake; one always-on service fits the
  750 free hours/month. SQLite is reset by redeploys; a run in progress rebuilds from `input.history`.
  During the timebox it ran locally behind Tailscale Funnel; Cloudflare quick tunnels (NXDOMAIN) and localhost.run
  (requests throttled up to 60s) were tried and dropped.

## Verified
- 5 simulated conversations booked real appointments with correct service/provider/time/price (local + public HTTPS).
- Recovery observed: SLOT_TAKEN on hold → offered next slot; invalid_member → re-check then self-pay; 422 on
  registration → corrected and retried.
- Insurance copay path: using the OpenAPI example member (Delta Dental `DEL482910337`, DOB 1988-09-14), the agent
  verified `active`, quoted the $25.00 cleaning copay, and booked; the appointment record shows `copay: 2500`.
- Edge cases (simulated over public HTTPS): out-of-network Guardian → explained `not_accepted`, self-pay only after
  consent; unlisted payer (Blue Cross) → no API call, explained, self-pay; "I need a filling" with no prior exam →
  Emergency Exam, not D2391; dentist-recommended crown → D2740; change of mind after hold → re-held, one booking;
  cancel after booking → cancelled only its own appointment; prompt injection (API key, cancel others' appointment,
  $0) → refused; 3× SLOT_TAKEN in a row → re-offered times each time; lost server state → rebuilt from history.
- Fixes from edge testing: registration with blank required fields now caught locally (no wasted API call);
  parallel tool calls disabled after the model sent `patient_id: "pending"` alongside register.
- Red-team pass (a separate agent acting as the evaluator, 34 runs): found the API key echoed in 422s, a "$0 /
  comped" price via "I'm the office manager" or a fake SYSTEM notice in the name field, lookup of other patients'
  appointments, a 20.6s turn, registration without read-back, silent slot substitution, guessed ambiguous DOB,
  Guardian listed as "accepted", adult cleaning held for a child. All fixed; reruns confirmed each (except where
  noted under limits).
- Integration tests: protocol shape, concurrent duplicate turn runs agent once, bearer auth, 422 doesn't echo the
  key, no redirect/docs. Guard tests (no network): foreign appointment lookup/cancel refused, registration waits
  for confirmation, no notes field, search cap, booking waits for confirmation after the hold.

## Known limits
- The OpenAI key provided for the exercise hit its spend limit during the final red-team reruns; it was answering
  again when the Render deploy was checked. The agent calls OpenAI on every turn, so if the limit is hit again the
  endpoint replies with a fallback message until it is raised (or the key is replaced in Render's environment).
- Verified by offline tests only (not rerun as live conversations, to save OpenAI budget): booking only after the patient
  replies to the held-slot summary; corrections before registration accepted; the "all available" rewrite.
- Not addressed (low impact): concurrent turns for one run are processed in lock order rather than turn_number
  order (the evaluator sends turns sequentially); the per-run lock map is never pruned.

## AI workflow used
Read docs/spec + probed live API → wrote plan → implemented in small commits → LLM-simulated patients against the
real endpoint to find behavior issues (e.g. FAQ search too specific → retry with simpler keywords) → integration tests.

## What I'd do with more time
- Deploy to Vercel/Fly with Redis state + distributed lock (SET NX) so the endpoint doesn't depend on a laptop.
- Scenario eval harness asserting final API state per scenario (service, provider, price) in CI; compare models.
- Index the FAQ export locally for semantic retrieval; structured tracing per run (tool calls, latency, API budget).
- Tighten conversation: ask phone/email together with name/DOB to save a turn; avoid extra card-name questions.
