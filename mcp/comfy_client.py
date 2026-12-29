"""Minimal async client for the ComfyUI HTTP API (the endpoints used by the MCP server).

Only depends on ``httpx2`` (a dependency of the ``mcp`` package).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx2


class ComfyError(Exception):
    """Base class for all ComfyUI client errors."""


class ComfyUnavailable(ComfyError):
    """ComfyUI could not be reached (connection refused, DNS, timeout on connect)."""


class ComfyRequestError(ComfyError):
    """ComfyUI rejected the request (HTTP 4xx/5xx), e.g. an invalid prompt graph."""


class ComfyJobError(ComfyError):
    """The prompt was accepted but execution failed or was interrupted."""


class ComfyTimeout(ComfyError):
    """The prompt is still queued/running after the caller's wait budget elapsed."""

    def __init__(self, prompt_id: str, state: str, elapsed: float):
        super().__init__(f"prompt {prompt_id} still {state} after {elapsed:.0f}s")
        self.prompt_id = prompt_id
        self.state = state
        self.elapsed = elapsed


@dataclass
class OutputImage:
    filename: str
    subfolder: str
    type: str


ProgressCallback = Callable[[str, str], Awaitable[None] | None]


def _format_prompt_error(payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)[:2000]
    parts: list[str] = []
    error = payload.get("error")
    if isinstance(error, dict):
        msg = error.get("message") or error.get("type") or "error"
        details = error.get("details")
        parts.append(f"{msg}: {details}" if details else str(msg))
    elif error:
        parts.append(str(error))
    node_errors = payload.get("node_errors")
    if isinstance(node_errors, dict):
        for node_id, info in node_errors.items():
            if not isinstance(info, dict):
                continue
            class_type = info.get("class_type", "?")
            for err in info.get("errors", []) or []:
                if isinstance(err, dict):
                    text = err.get("message", "error")
                    details = err.get("details")
                    parts.append(f"node {node_id} ({class_type}): {text}" + (f" - {details}" if details else ""))
    return "; ".join(parts) or str(payload)[:2000]


class ComfyClient:
    def __init__(self, base_url: str, *, http: httpx2.AsyncClient | None = None, request_timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self._owns_http = http is None
        self._http = http or httpx2.AsyncClient(
            base_url=self.base_url,
            timeout=httpx2.Timeout(connect=10.0, read=request_timeout, write=request_timeout, pool=10.0),
        )
        self.client_id = f"qwen-image-mcp-{uuid.uuid4().hex[:12]}"

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        try:
            return await self._http.request(method, path, **kwargs)
        except httpx2.TimeoutException as exc:
            raise ComfyUnavailable(f"ComfyUI at {self.base_url} timed out ({exc.__class__.__name__})") from exc
        except httpx2.HTTPError as exc:
            raise ComfyUnavailable(f"ComfyUI at {self.base_url} is not reachable: {exc}") from exc

    async def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = await self._request(method, path, **kwargs)
        if resp.status_code >= 400:
            try:
                payload = resp.json()
            except Exception:
                payload = resp.text[:2000]
            raise ComfyRequestError(f"{method} {path} -> HTTP {resp.status_code}: {_format_prompt_error(payload)}")
        return resp.json()

    # ---- read-only endpoints -------------------------------------------------

    async def system_stats(self) -> dict[str, Any]:
        return await self._json("GET", "/api/system_stats")

    async def list_models(self, folder: str) -> list[str]:
        return await self._json("GET", f"/api/models/{folder}")

    async def get_queue(self) -> dict[str, Any]:
        return await self._json("GET", "/api/queue")

    async def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        data = await self._json("GET", f"/api/history/{prompt_id}")
        entry = data.get(prompt_id) if isinstance(data, dict) else None
        return entry if isinstance(entry, dict) else None

    # ---- job control ---------------------------------------------------------

    async def queue_prompt(self, graph: dict[str, Any]) -> str:
        resp = await self._request("POST", "/api/prompt", json={"prompt": graph, "client_id": self.client_id})
        try:
            payload = resp.json()
        except Exception:
            payload = resp.text[:2000]
        if resp.status_code >= 400:
            raise ComfyRequestError(f"ComfyUI rejected the workflow (HTTP {resp.status_code}): {_format_prompt_error(payload)}")
        prompt_id = payload.get("prompt_id") if isinstance(payload, dict) else None
        if not prompt_id:
            raise ComfyRequestError(f"ComfyUI returned no prompt_id: {str(payload)[:500]}")
        return str(prompt_id)

    async def interrupt(self, prompt_id: str | None = None) -> None:
        body = {"prompt_id": prompt_id} if prompt_id else {}
        resp = await self._request("POST", "/api/interrupt", json=body)
        if resp.status_code >= 400:
            raise ComfyRequestError(f"POST /api/interrupt -> HTTP {resp.status_code}")

    async def free(self, *, unload_models: bool = True, free_memory: bool = True) -> None:
        resp = await self._request("POST", "/api/free", json={"unload_models": unload_models, "free_memory": free_memory})
        if resp.status_code >= 400:
            raise ComfyRequestError(f"POST /api/free -> HTTP {resp.status_code}")

    # ---- images --------------------------------------------------------------

    async def upload_image(self, data: bytes, filename: str, *, overwrite: bool = True) -> str:
        """Upload an image into ComfyUI's input directory; returns the name to use in LoadImage."""
        resp = await self._request(
            "POST",
            "/api/upload/image",
            data={"overwrite": "true" if overwrite else "false", "type": "input"},
            files={"image": (filename, data, "application/octet-stream")},
        )
        if resp.status_code >= 400:
            raise ComfyRequestError(f"POST /api/upload/image -> HTTP {resp.status_code}: {resp.text[:500]}")
        payload = resp.json()
        name = payload.get("name")
        if not name:
            raise ComfyRequestError(f"upload returned no filename: {payload}")
        subfolder = payload.get("subfolder") or ""
        return f"{subfolder}/{name}" if subfolder else name

    async def view_image(self, image: OutputImage) -> bytes:
        resp = await self._request(
            "GET",
            "/api/view",
            params={"filename": image.filename, "subfolder": image.subfolder, "type": image.type},
        )
        if resp.status_code >= 400:
            raise ComfyRequestError(f"GET /api/view -> HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.content

    # ---- waiting -------------------------------------------------------------

    @staticmethod
    def _queue_state(queue: dict[str, Any], prompt_id: str) -> tuple[str, int]:
        """Return (state, position) where state is 'running', 'pending' or 'unknown'."""
        for item in queue.get("queue_running", []) or []:
            if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id:
                return "running", 0
        for position, item in enumerate(queue.get("queue_pending", []) or [], start=1):
            if isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == prompt_id:
                return "pending", position
        return "unknown", 0

    @staticmethod
    def _raise_for_status(entry: dict[str, Any]) -> None:
        status = entry.get("status") or {}
        status_str = status.get("status_str")
        if status_str == "success":
            return
        messages = status.get("messages") or []
        for event, data in messages:
            if event == "execution_error" and isinstance(data, dict):
                exc_type = data.get("exception_type", "error")
                exc_msg = (data.get("exception_message") or "").strip()
                node = data.get("node_type") or data.get("node_id")
                raise ComfyJobError(f"ComfyUI execution failed in {node}: {exc_type}: {exc_msg}")
            if event == "execution_interrupted":
                raise ComfyJobError("ComfyUI execution was interrupted")
        raise ComfyJobError(f"ComfyUI execution ended with status {status_str!r}")

    async def wait_for_prompt(
        self,
        prompt_id: str,
        *,
        timeout: float,
        poll_interval: float = 1.0,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Wait until the prompt finishes. Returns the history entry on success.

        Raises ComfyJobError on execution failure and ComfyTimeout if still running after
        ``timeout`` seconds (the job keeps running in ComfyUI).
        """
        start = time.monotonic()
        last_state: str | None = None
        missing_polls = 0

        async def notify(state: str, message: str) -> None:
            nonlocal last_state
            if state == last_state:
                return
            last_state = state
            if on_progress is not None:
                result = on_progress(state, message)
                if asyncio.iscoroutine(result):
                    await result

        while True:
            entry = await self.get_history(prompt_id)
            if entry is not None:
                self._raise_for_status(entry)
                await notify("done", "finished")
                return entry

            queue = await self.get_queue()
            state, position = self._queue_state(queue, prompt_id)
            if state == "running":
                missing_polls = 0
                await notify("running", "sampling")
            elif state == "pending":
                missing_polls = 0
                await notify(f"pending:{position}", f"queued (position {position})")
            else:
                missing_polls += 1
                if missing_polls >= 3:
                    # Not in the queue and not in history: the server restarted or the job was dropped.
                    entry = await self.get_history(prompt_id)
                    if entry is not None:
                        self._raise_for_status(entry)
                        return entry
                    raise ComfyJobError(f"prompt {prompt_id} disappeared from the ComfyUI queue (server restarted?)")

            elapsed = time.monotonic() - start
            if elapsed >= timeout:
                raise ComfyTimeout(prompt_id, state if state != "unknown" else "unknown", elapsed)
            await asyncio.sleep(poll_interval)

    @staticmethod
    def output_images(entry: dict[str, Any], node_id: str = "9") -> list[OutputImage]:
        outputs = entry.get("outputs") or {}
        node_out = outputs.get(node_id) or {}
        images = []
        for item in node_out.get("images", []) or []:
            if isinstance(item, dict) and item.get("filename"):
                images.append(OutputImage(item["filename"], item.get("subfolder", "") or "", item.get("type", "output") or "output"))
        return images
