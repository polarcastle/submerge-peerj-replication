import sys
import threading
import time
from types import SimpleNamespace

from submerge.eval.vllm_cache_reset import install_native_cache_reset, request_native_prefix_reset
from submerge.serving.schema import token_ids_sha256


def test_reset_handshake_requires_idle_scheduler_and_targets_frozen_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBMERGE_NATIVE_EVICTION", "1")
    monkeypatch.setenv("SUBMERGE_RESET_DIR", str(tmp_path))

    class Scheduler:
        def schedule(self):
            self.schedule_calls += 1
            return "scheduled"

        def reset_prefix_cache(self):
            assert self.running == []
            self.reset_calls += 1
            return True

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler",
                        SimpleNamespace(Scheduler=Scheduler))
    install_native_cache_reset()
    scheduler = Scheduler()
    scheduler.running = []
    scheduler.schedule_calls = 0
    scheduler.reset_calls = 0
    scheduler.waiting = [SimpleNamespace(prompt_token_ids=[5, 6, 7])]
    result = []
    thread = threading.Thread(target=lambda: result.append(
        request_native_prefix_reset(tmp_path, [5, 6, 7], timeout_s=5)))
    thread.start()
    for _ in range(1000):
        if (tmp_path / "request.json").is_file():
            break
        time.sleep(0.001)
    else:
        raise TimeoutError("reset request was not written")
    assert scheduler.schedule() == "scheduled"
    thread.join(timeout=5)
    assert thread.is_alive() is False
    assert result[0]["success"] is True
    assert result[0]["target_sha256"] == token_ids_sha256([5, 6, 7])
    assert scheduler.reset_calls == 1
    assert not (tmp_path / "request.json").exists()
