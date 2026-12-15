"""Code-enforced guards in app/tools.py. Each case is refused before any Scheduling API call is made."""

import json

from app.dental_api import DentalClient
from app.store import RunState
from app.tools import TOOL_SCHEMAS, execute_tool

# Unreachable on purpose: a guard that wrongly let a call through would fail with NETWORK_ERROR.
OFFLINE = DentalClient("http://127.0.0.1:9", "test-key")
DETAILS = {"status": "returning", "first_name": "Ana", "last_name": "Diaz", "date_of_birth": "1990-03-04",
           "phone": "303-555-0101", "email": "ana@example.com"}


async def _call(run: RunState, name: str, args: dict) -> dict:
    return json.loads(await execute_tool(name, json.dumps(args), OFFLINE, run))


async def test_lookup_and_cancel_refuse_appointments_from_other_conversations() -> None:
    run = RunState(run_id="guards", facts={"appointment_ids": ["mine"]})
    for tool in ("get_appointment", "cancel_appointment"):
        assert (await _call(run, tool, {"appointment_id": "someone-elses"}))["error"]["code"] == "NOT_ALLOWED"


async def test_registration_waits_for_confirmation_in_a_later_message() -> None:
    run = RunState(run_id="guards", messages=[{"role": "user", "content": "I'm Ana Diaz ..."}])
    assert (await _call(run, "register_patient", DETAILS))["status"] == "NOT_YET_SENT"
    # Calling again in the same turn (no patient confirmation yet) still doesn't create the record.
    assert (await _call(run, "register_patient", DETAILS))["status"] == "NOT_YET_SENT"
    # Details changed after the read-back: they must be read back again.
    run.messages.append({"role": "user", "content": "Yes, and my email is ana.d@example.com"})
    changed = {**DETAILS, "email": "ana.d@example.com"}
    assert (await _call(run, "register_patient", changed))["status"] == "NOT_YET_SENT"


async def test_confirm_appointment_takes_no_free_text_notes() -> None:
    confirm = next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "confirm_appointment")
    assert set(confirm["function"]["parameters"]["properties"]) == {"hold_id"}


async def test_availability_searches_are_capped_per_patient_message() -> None:
    search = {"function": {"name": "search_availability", "arguments": "{}"}}
    run = RunState(run_id="guards", facts={"patient_id": "p1"}, messages=[
        {"role": "user", "content": "List every time you have"},
        *({"role": "assistant", "content": None, "tool_calls": [search]} for _ in range(4)),
    ])
    result = await _call(run, "search_availability", {"service": "D1110", "patient_id": "p1"})
    assert result["error"]["code"] == "SEARCH_LIMIT"


async def test_booking_waits_for_confirmation_after_the_hold() -> None:
    run = RunState(run_id="guards", messages=[{"role": "user", "content": "Book the earliest"}],
                   facts={"holds": {"h1": 1}})
    assert (await _call(run, "confirm_appointment", {"hold_id": "h1"}))["error"]["code"] == "NOT_YET_CONFIRMED"
