"""Chat with the agent as the patient, over the same protocol the evaluator uses.

Usage: uv run python scripts/chat.py [--url https://<host>]
Type messages as the patient; Ctrl-D or /quit exits. Prints any appointment
the run booked, fetched from the Scheduling API.
"""

import argparse
import asyncio
import os
import uuid

import httpx
from dotenv import load_dotenv

from simulate import booked_summary

load_dotenv()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    run_id = f"chat-{uuid.uuid4().hex[:8]}"
    token = os.environ.get("AGENT_BEARER_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    history: list[dict[str, str]] = []
    print(f"run_id={run_id}  endpoint={args.url}  (Ctrl-D or /quit to exit)\n")

    async with httpx.AsyncClient(timeout=30, headers=headers) as http:
        for turn_number in range(1, 1000):
            try:
                message = input("you> ").strip()
            except EOFError:
                break
            if message == "/quit":
                break
            if not message:
                continue
            request = {
                "protocol_version": "candidate-agent/1", "run_id": run_id, "turn_id": uuid.uuid4().hex,
                "turn_number": turn_number, "input": {"message": message, "history": list(history)},
                "resources": {"dental_api": {"base_url": os.environ["DENTAL_API_BASE_URL"],
                                             "api_key": os.environ["DENTAL_API_KEY"]}},
            }
            response = await http.post(f"{args.url}/evaluation-turn", json=request)
            response.raise_for_status()
            body = response.json()
            print(f"\nagent [{body['status']}]> {body['output']['message']}\n")
            history += [{"role": "patient", "content": message}, {"role": "agent", "content": body["output"]["message"]}]
        print("\n" + await booked_summary(http, run_id))


if __name__ == "__main__":
    asyncio.run(main())
