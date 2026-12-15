"""HTTP connector for the Cedar Ridge Scheduling API.

Every call returns a plain dict for the LLM to read. Non-2xx responses are not
raised: they come back as the API's error envelope plus `http_status`, because
the agent is expected to read the error and recover. Transport failures are
returned the same way with code `NETWORK_ERROR`.

The API key is held only in memory for the duration of one turn and is never
logged or returned.
"""

import asyncio
import logging
from typing import Any

import httpx

logger = logging.getLogger("dental_api")

REQUEST_TIMEOUT_SECONDS = 5.0
RETRY_ATTEMPTS = 1  # worst case ~10.4s per call, inside the turn limit
RETRY_BACKOFF_SECONDS = 0.4
RETRYABLE_STATUSES = {500, 502, 503, 504}

JsonDict = dict[str, Any]


class DentalClient:
    """Thin async client scoped to one run's base URL and API key."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/api/v1",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: JsonDict | None = None,
        json: JsonDict | None = None,
        retry: bool = True,
    ) -> JsonDict:
        """Send one request. Retries timeouts/5xx only when `retry` is True.

        Callers pass retry=False for non-idempotent writes (patient creation)
        so a slow-but-successful request can't create a duplicate record.
        """
        attempts = RETRY_ATTEMPTS + 1 if retry else 1
        last_error: JsonDict = {}
        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.request(method, path, params=_drop_none(params), json=json)
            except httpx.TransportError as exc:
                logger.warning("%s %s transport error (attempt %d): %s", method, path, attempt, type(exc).__name__)
                last_error = _error("NETWORK_ERROR", f"{type(exc).__name__} calling {method} {path}", 0)
            else:
                logger.info("%s %s -> %d (attempt %d)", method, path, response.status_code, attempt)
                body = _parse_body(response)
                if response.is_success:
                    return body
                last_error = {**body, "http_status": response.status_code}
                if response.status_code not in RETRYABLE_STATUSES:
                    return last_error
            if attempt < attempts:
                await asyncio.sleep(RETRY_BACKOFF_SECONDS * attempt)
        return last_error


def _drop_none(params: JsonDict | None) -> JsonDict | None:
    if params is None:
        return None
    return {k: v for k, v in params.items() if v is not None}


def _parse_body(response: httpx.Response) -> JsonDict:
    try:
        body = response.json()
    except ValueError:
        return _error("NON_JSON_RESPONSE", response.text[:500], response.status_code)
    return body if isinstance(body, dict) else {"data": body}


def _error(code: str, message: str, status: int) -> JsonDict:
    return {"error": {"code": code, "message": message, "details": {}}, "http_status": status}
