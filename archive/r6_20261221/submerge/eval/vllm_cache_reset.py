"""Controlled native-prefix eviction without touching compressed request states."""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..serving.schema import token_ids_sha256


def install_native_cache_reset(debug_write=None) -> None:
    if os.environ.get("SUBMERGE_NATIVE_EVICTION") != "1":
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, "_submerge_reset_installed", False):
        return
    control = os.environ.get("SUBMERGE_RESET_DIR")
    if not control:
        raise RuntimeError("native-prefix eviction requires a reset-control directory")
    root = Path(control)
    root.mkdir(parents=True, exist_ok=True)
    original = Scheduler.schedule

    def schedule_with_reset(scheduler, *args, **kwargs):
        request_path = root / "request.json"
        if request_path.is_file():
            request = json.loads(request_path.read_text())
            if scheduler.running:
                raise RuntimeError("native-prefix reset requires an empty running set")
            target_present = any(token_ids_sha256(item.prompt_token_ids) == request["target_sha256"]
                                 for item in scheduler.waiting)
            if target_present:
                success = scheduler.reset_prefix_cache()
                record = {"event": "native_prefix_reset", "sequence": request["sequence"],
                          "target_sha256": request["target_sha256"], "success": bool(success)}
                temporary = root / f"response_{request['sequence']}.tmp"
                temporary.write_text(json.dumps(record) + "\n")
                os.replace(temporary, root / f"response_{request['sequence']}.json")
                if debug_write is not None:
                    debug_write(record)
                request_path.unlink()
                if not success:
                    raise RuntimeError("vLLM refused to reset the native prefix cache")
        return original(scheduler, *args, **kwargs)

    Scheduler.schedule = schedule_with_reset
    Scheduler._submerge_reset_installed = True
    Scheduler._submerge_original_schedule_for_reset = original


def request_native_prefix_reset(control, token_ids, *, submit=None, timeout_s: float = 30.0) -> dict:
    import time
    root = Path(control)
    root.mkdir(parents=True, exist_ok=True)
    sequence = time.monotonic_ns()
    target = token_ids_sha256(token_ids)
    temporary = root / "request.tmp"
    temporary.write_text(json.dumps({"sequence": sequence, "target_sha256": target}) + "\n")
    os.replace(temporary, root / "request.json")
    if submit is not None:
        submit()
    response = root / f"response_{sequence}.json"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if response.is_file():
            record = json.loads(response.read_text())
            if record["target_sha256"] != target or not record["success"]:
                raise RuntimeError("native-prefix reset response is invalid")
            return record
        time.sleep(0.002)
    raise TimeoutError("timed out waiting for native-prefix eviction")
