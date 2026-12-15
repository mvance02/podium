# Requirements (as provided)

## The mission
Build an AI agent that books a dental appointment through natural conversation with a patient while calling a real scheduling API. The patient knows things like their name, the type of visit they want, and their insurance — but they won't know the API, endpoints, or internal codes. That part's on the agent to figure out. Expect back-and-forth: call the API, see what's still missing, ask the patient, call again.

## High-level flow
1. Understand the patient and their visit.
2. Identify or create them, and verify insurance or self-pay.
3. Find a suitable office, service, and time.
4. Hold, confirm, and book.
5. Use the API docs to fill in exact details and recover gracefully from errors.

## Sandbox
- OpenAI key: provided (stored in `.env`, not committed)
- Base URL: https://dental-challenge.podium-dev.com/
- API key: provided (stored in `.env`, not committed)
- Challenge guide: https://dental-challenge.podium-dev.com/
- API docs: https://dental-challenge.podium-dev.com/docs
- Deliverable: a reachable HTTPS agent endpoint that follows https://dental-challenge.podium-dev.com/agent-protocol.md
