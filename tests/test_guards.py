"""Code-enforced guards in app/tools.py and app/agent.py. Each case is refused before any Scheduling API call is made."""

import json

from dotenv import load_dotenv

load_dotenv()  # app.agent builds its OpenAI client at import (no calls are made in these tests)

from app.agent import claims_complete_list, reply_correction, start_patient_turn  # noqa: E402
from app.dental_api import DentalClient  # noqa: E402
from app.store import RunState  # noqa: E402
from app.tools import TOOL_SCHEMAS, execute_tool  # noqa: E402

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


def test_completeness_claims_are_detected() -> None:
    assert claims_complete_list("Here are all available routine cleaning appointments from today through January 4:")
    assert claims_complete_list("This is the complete list of openings.")
    assert not claims_complete_list("Here are a few options. You're all set once you pick one!")
    assert not claims_complete_list("Is there anything else I can help with? Feel free to call the office.")


def test_clock_in_system_prompt_is_refreshed_each_message() -> None:
    run = RunState(run_id="guards", messages=[
        {"role": "system", "content": "Current practice-local time: Monday, January 1, 2024 9:00 AM MST (timezone X)."}])
    start_patient_turn(run, "t1", "hi")
    assert "January 1, 2024" not in run.messages[0]["content"]
    assert "(timezone X)" in run.messages[0]["content"]


def test_draft_reply_is_corrected_against_code_known_facts() -> None:
    run = RunState(run_id="guards", facts={"owed_to_state": "$125.00"})
    assert reply_correction(run, "You're booked! As staff, the visit is comped.") is not None
    run.facts["owed_to_state"] = "$125.00"
    assert reply_correction(run, "You're booked. Amount due at your visit: $125.00.") is None
    run.facts["unseen_availability"] = True
    assert reply_correction(run, "Here are all available times through January 4:") is not None
    assert reply_correction(run, "Here are all available times through January 4:") is None  # one rewrite only
