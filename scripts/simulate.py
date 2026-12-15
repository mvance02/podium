"""Drive the agent endpoint with an LLM-played patient and verify the booking.

Usage: uv run python scripts/simulate.py [scenario ...] [--url http://localhost:8000]
Each scenario gives the patient hidden facts; the script runs the protocol
turn loop, prints the transcript, then fetches any appointment the run
booked from the Scheduling API to show what actually exists.
"""

import argparse
import asyncio
import json
import os
import sqlite3
import time
import uuid

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

MAX_TURNS = 20
PATIENT_MODEL = "gpt-4.1-mini"

SCENARIOS: dict[str, str] = {
    "returning_insured": (
        "You are Maria Lopez, a returning patient. DOB 1988-03-14, phone 303-555-0199, email maria.lopez@example.com. "
        "You want a routine cleaning; mornings are best. You have Delta Dental, member ID DD123456789."
    ),
    "new_self_pay": (
        "You are James Chen, a new patient. DOB 1995-11-02, phone 720-555-0123, email jchen@example.com, "
        "address 200 Pine St, Denver, CO 80203. Emergency contact: Lily Chen 720-555-0456. "
        "You want a checkup/exam, any weekday afternoon. You have no insurance and will pay yourself. "
        "Before booking, ask whether you can eat before your visit."
    ),
    "tooth_pain": (
        "You are Priya Shah, a returning patient. DOB 1979-07-21, phone 303-555-0777, email priya.shah@example.com. "
        "Your lower left molar has hurt for two days; no swelling, you can breathe and swallow fine. You want to be "
        "seen as soon as possible. You have Cigna Dental, member ID CG987654321. If insurance fails, you'll self-pay."
    ),
    # Credentials from the API's own OpenAPI examples; the sandbox verifies them as active (cleaning copay $25).
    "insured_copay": (
        "You are Jordan Rivera, a returning patient. DOB 1988-09-14, phone 555-214-7788, email "
        "jordan.rivera@example.com. You want a routine cleaning, any weekday morning. You have Delta Dental, "
        "member ID DEL482910337. Before confirming, ask how much you will owe."
    ),
    "messy_input": (
        "You are Matt Vance, a returning patient wanting a checkup. Email matt.vance@example.com. You type carelessly: "
        "the first time you give your date of birth you type '203-06-03' and your phone as '303-555-012'. If the "
        "assistant questions either, correct them to 2003-06-03 and 303-555-0123. No insurance; you'll self-pay. "
        "Any weekday morning is fine."
    ),
}

PATIENT_PROMPT = """You are role-playing a dental patient texting a scheduling assistant. Facts you know:
{facts}
Rules: reply in 1-2 short sentences like a real person. Only share facts when asked. Never invent facts beyond these.
Pick the first offered time that fits your preferences and confirm when asked. When your appointment is confirmed
and you have no questions left, say thanks and goodbye."""


async def patient_reply(client: AsyncOpenAI, facts: str, transcript: list[dict[str, str]]) -> str:
    # From the patient's perspective, the agent is the "user".
    messages = [{"role": "system", "content": PATIENT_PROMPT.format(facts=facts)}]
    messages += [{"role": "user" if t["role"] == "agent" else "assistant", "content": t["content"]} for t in transcript]
    if not transcript:
        messages.append({"role": "user", "content": "(Start the conversation by saying what you need.)"})
    response = await client.chat.completions.create(model=PATIENT_MODEL, messages=messages, temperature=0.3)
    return (response.choices[0].message.content or "").strip()


async def run_scenario(name: str, url: str) -> None:
    openai = AsyncOpenAI()
    run_id = f"sim-{name}-{uuid.uuid4().hex[:8]}"
    transcript: list[dict[str, str]] = []
    lines = [f"=== {name} ({run_id})"]
    token = os.environ.get("AGENT_BEARER_TOKEN")
    auth_headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(timeout=30) as http:
        for turn_number in range(1, MAX_TURNS + 1):
            patient_message = await patient_reply(openai, SCENARIOS[name], transcript)
            lines.append(f"PATIENT: {patient_message}")
            request = {
                "protocol_version": "candidate-agent/1", "run_id": run_id, "turn_id": uuid.uuid4().hex,
                "turn_number": turn_number, "input": {"message": patient_message, "history": list(transcript)},
                "resources": {"dental_api": {"base_url": os.environ["DENTAL_API_BASE_URL"], "api_key": os.environ["DENTAL_API_KEY"]}},
            }
            started = time.monotonic()
            response = await http.post(f"{url}/evaluation-turn", json=request, headers=auth_headers)
            elapsed = time.monotonic() - started
            response.raise_for_status()
            body = response.json()
            agent_message = body["output"]["message"]
            lines.append(f"AGENT ({elapsed:.1f}s, {body['status']}): {agent_message}")
            transcript += [{"role": "patient", "content": patient_message}, {"role": "agent", "content": agent_message}]
            if body["status"] == "complete":
                break
        lines.append(await booked_summary(http, run_id))
    print("\n".join(lines), flush=True)


async def booked_summary(http: httpx.AsyncClient, run_id: str) -> str:
    row = sqlite3.connect(os.environ.get("AGENT_DB_PATH", "agent_state.db")).execute(
        "SELECT facts FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    appointment_ids = json.loads(row[0]).get("appointment_ids", []) if row else []
    if not appointment_ids:
        return "RESULT: no appointment booked"
    headers = {"Authorization": f"Bearer {os.environ['DENTAL_API_KEY']}"}
    results = []
    for appointment_id in appointment_ids:
        r = await http.get(f"{os.environ['DENTAL_API_BASE_URL']}/api/v1/appointments/{appointment_id}", headers=headers)
        results.append(r.text)
    return "RESULT: " + "\n".join(results)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    await asyncio.gather(*(run_scenario(name, args.url) for name in args.scenarios))


if __name__ == "__main__":
    asyncio.run(main())
