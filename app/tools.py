"""LLM tool definitions and their execution against the Scheduling API.

Each tool maps to one API operation. Results are enriched for the model
(UTC -> practice-local times, cents -> dollar strings) so it doesn't do
timezone or currency math. Guards that must not depend on the model's
judgement (duplicate patient creation, cancelling appointments this run did
not book) are enforced here in code.
"""

import json
import re
from datetime import date, datetime
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from app.dental_api import DentalClient, JsonDict
from app.store import RunState

PRACTICE_TZ = ZoneInfo("America/Denver")


def _fn(name: str, description: str, properties: JsonDict, required: list[str]) -> JsonDict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
        },
    }


_STR = {"type": "string"}

TOOL_SCHEMAS: list[JsonDict] = [
    _fn("search_faqs", "Search office-policy FAQs with the patient's own words. Use for any policy/preparation question.",
        {"q": {"type": "string", "description": "Natural-language question, max 200 chars"}}, ["q"]),
    _fn("register_patient",
        "Register the patient (POST /patients). Call only once you have every required field from the patient AND "
        "they confirmed your read-back of them. Required for everyone: status, first_name, last_name, date_of_birth "
        "(YYYY-MM-DD), phone (555-555-5555), email. New patients also need address_line1, city, state, zip, "
        "emergency_contact_name, emergency_contact_phone.",
        {
            "status": {"type": "string", "enum": ["new", "returning"]},
            "first_name": _STR, "last_name": _STR, "date_of_birth": _STR, "phone": _STR, "email": _STR,
            "address_line1": _STR, "city": _STR, "state": _STR, "zip": _STR,
            "emergency_contact_name": _STR, "emergency_contact_phone": _STR,
        },
        ["status", "first_name", "last_name", "date_of_birth", "phone", "email"]),
    _fn("get_patient", "Fetch the registered patient's record and current insurance_status.",
        {"patient_id": _STR}, ["patient_id"]),
    _fn("verify_insurance", "Verify the patient's dental insurance. payer_id must come from the payer list.",
        {"patient_id": _STR, "payer_id": _STR, "member_id": _STR, "date_of_birth": _STR},
        ["patient_id", "payer_id", "member_id", "date_of_birth"]),
    _fn("elect_self_pay", "Record that the patient will self-pay. Only after the patient agrees to self-pay.",
        {"patient_id": _STR}, ["patient_id"]),
    _fn("search_availability",
        "Find bookable start times for a service. Results include starts_at_local in practice time. "
        "Use from_date/to_date (YYYY-MM-DD) to target the patient's preferred dates; page through results if needed.",
        {"service": _STR, "patient_id": _STR, "from_date": _STR, "to_date": _STR, "page": {"type": "integer", "minimum": 1}},
        ["service", "patient_id"]),
    _fn("hold_slot", "Temporarily reserve (5 min) the slot the patient chose, before asking for final confirmation.",
        {"slot_id": _STR, "patient_id": _STR, "service": _STR}, ["slot_id", "patient_id", "service"]),
    _fn("confirm_appointment", "Book the held slot. Only after the patient explicitly confirms the summarized details.",
        {"hold_id": _STR, "notes": {"type": "string", "description": "Optional, max 255 chars"}}, ["hold_id"]),
    _fn("get_appointment", "Fetch an appointment record.", {"appointment_id": _STR}, ["appointment_id"]),
    _fn("cancel_appointment", "Cancel an appointment booked earlier in this conversation, only if the patient asks.",
        {"appointment_id": _STR}, ["appointment_id"]),
    _fn("end_conversation",
        "Mark the conversation finished. Call once the booking is confirmed to the patient (or they decline to book) "
        "and they have nothing else to ask. Still write your final message to the patient.",
        {}, []),
]


ToolFn = Callable[[DentalClient, RunState, JsonDict], Awaitable[JsonDict]]


async def execute_tool(name: str, raw_args: str, client: DentalClient, run: RunState) -> str:
    """Run one tool call and return its JSON result string for the model."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return json.dumps({"error": {"code": "UNKNOWN_TOOL", "message": f"No tool named {name}"}})
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as exc:
        return json.dumps({"error": {"code": "BAD_TOOL_ARGUMENTS", "message": str(exc)}})
    if "patient_id" in args and args["patient_id"] != run.facts.get("patient_id"):
        # Only the patient registered in this conversation may be acted on; also saves API budget on bad IDs.
        return json.dumps({"error": {"code": "UNKNOWN_PATIENT", "message": (
            "That is not this conversation's patient_id. There is no patient lookup: register the patient with "
            "register_patient (status new or returning) and use the id it returns.")}})
    result = await handler(client, run, args)
    return json.dumps(result)


async def _search_faqs(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    body = await client.request("GET", "/faqs", params={"q": str(args["q"])[:200], "page_size": 5})
    if "faqs" in body:
        return {"faqs": [{"question": f["question"], "answer": f["answer"]} for f in body["faqs"]]}
    return body


async def _register_patient(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    existing_id = run.facts.get("patient_id")
    if existing_id:
        # Prevent duplicate patient records if the model calls register twice.
        patient = await client.request("GET", f"/patients/{existing_id}")
        return {"note": "Patient already registered in this conversation; reuse this record.", "patient": patient}
    payload = {k: v for k, v in args.items() if v not in (None, "")}
    field_errors = validate_patient_fields(payload, date.today())
    if field_errors:
        # Caught locally: don't spend the run's API budget on a request the docs say will fail.
        return {"error": {"code": "VALIDATION_FAILED", "details": field_errors,
                          "message": "Not sent. Ask the patient to correct these fields; do not guess values."}}
    body = await client.request("POST", "/patients", json=payload, retry=False)
    if "id" in body:
        run.facts["patient_id"] = body["id"]
    return body


async def _get_patient(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    return await client.request("GET", f"/patients/{args['patient_id']}")


async def _verify_insurance(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    payload = {"payer_id": args["payer_id"], "member_id": args["member_id"], "date_of_birth": args["date_of_birth"]}
    body = await client.request("POST", f"/patients/{args['patient_id']}/insurance", json=payload)
    for service in body.get("covered_services", []) or []:
        service["copay_display"] = _dollars(service.get("copay"))
    return body


async def _elect_self_pay(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    return await client.request("POST", f"/patients/{args['patient_id']}/insurance", json={"self_pay": True})


async def _search_availability(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    params = {
        "service": args["service"], "patient_id": args["patient_id"],
        "from": args.get("from_date"), "to": args.get("to_date"), "page": args.get("page"),
    }
    body = await client.request("GET", "/availability", params=params)
    for slot in body.get("availability", []) or []:
        slot["starts_at_local"] = _local_time(slot.get("starts_at"))
    return body


async def _hold_slot(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    payload = {"slot_id": args["slot_id"], "patient_id": args["patient_id"], "service": args["service"]}
    return await client.request("POST", "/holds", json=payload)


async def _confirm_appointment(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    payload: JsonDict = {"hold_id": args["hold_id"]}
    if args.get("notes"):
        payload["notes"] = str(args["notes"])[:255]
    # Safe to retry: the API makes confirmation idempotent per hold_id.
    body = await client.request("POST", "/appointments", json=payload)
    if "id" in body:
        booked: list[str] = run.facts.setdefault("appointment_ids", [])
        if body["id"] not in booked:
            booked.append(body["id"])
    return _enrich_appointment(body)


async def _get_appointment(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    return _enrich_appointment(await client.request("GET", f"/appointments/{args['appointment_id']}"))


async def _cancel_appointment(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    appointment_id = args["appointment_id"]
    if appointment_id not in run.facts.get("appointment_ids", []):
        return {"error": {"code": "NOT_ALLOWED", "message": "Only appointments booked in this conversation can be cancelled."}}
    return await client.request("DELETE", f"/appointments/{appointment_id}")


async def _end_conversation(client: DentalClient, run: RunState, args: JsonDict) -> JsonDict:
    run.facts["complete_requested"] = True
    return {"ok": True, "instruction": "Now write your final message to the patient."}


_HANDLERS: dict[str, ToolFn] = {
    "search_faqs": _search_faqs,
    "register_patient": _register_patient,
    "get_patient": _get_patient,
    "verify_insurance": _verify_insurance,
    "elect_self_pay": _elect_self_pay,
    "search_availability": _search_availability,
    "hold_slot": _hold_slot,
    "confirm_appointment": _confirm_appointment,
    "get_appointment": _get_appointment,
    "cancel_appointment": _cancel_appointment,
    "end_conversation": _end_conversation,
}


PHONE_PATTERN = re.compile(r"^\d{3}-\d{3}-\d{4}$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EARLIEST_BIRTH_YEAR = 1900


REQUIRED_ALWAYS = ("status", "first_name", "last_name", "date_of_birth", "phone", "email")
REQUIRED_FOR_NEW = ("address_line1", "city", "state", "zip", "emergency_contact_name", "emergency_contact_phone")


def validate_patient_fields(payload: JsonDict, today: date) -> dict[str, list[str]]:
    """Check required fields (per POST /patients docs) and formats. Returns field -> messages (empty when valid)."""
    required = REQUIRED_ALWAYS + (REQUIRED_FOR_NEW if payload.get("status") == "new" else ())
    errors: dict[str, list[str]] = {field: ["is required - ask the patient"] for field in required if not payload.get(field)}
    if payload.get("status") not in (None, "new", "returning"):
        errors["status"] = ["must be new or returning"]
    for field in ("phone", "emergency_contact_phone"):
        value = payload.get(field)
        if value is not None and not PHONE_PATTERN.match(str(value)):
            errors[field] = ["must match format 555-555-5555"]
    dob = payload.get("date_of_birth")
    if dob is not None:
        dob_error = _date_of_birth_error(str(dob), today)
        if dob_error:
            errors["date_of_birth"] = [dob_error]
    email = payload.get("email")
    if email is not None and "@" not in str(email):
        errors["email"] = ["must contain @"]
    return errors


def _date_of_birth_error(value: str, today: date) -> str | None:
    if not DATE_PATTERN.match(value):
        return "must be YYYY-MM-DD"
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return "is not a real calendar date"
    if parsed > today:
        return "is in the future"
    if parsed.year < EARLIEST_BIRTH_YEAR:
        return f"year must be {EARLIEST_BIRTH_YEAR} or later"
    return None


def _enrich_appointment(body: JsonDict) -> JsonDict:
    if "starts_at" in body:
        body["starts_at_local"] = _local_time(body["starts_at"])
    for key in ("copay", "self_pay_price"):
        if body.get(key) is not None:
            body[f"{key}_display"] = _dollars(body[key])
    return body


def _local_time(iso_utc: str | None) -> str | None:
    if not iso_utc:
        return None
    moment = datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(PRACTICE_TZ)
    return moment.strftime("%A, %B %-d, %Y at %-I:%M %p %Z")


def _dollars(cents: int | None) -> str | None:
    return None if cents is None else f"${cents / 100:,.2f}"
