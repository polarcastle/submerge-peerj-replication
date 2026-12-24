"""Expose a controlled KV-only discard endpoint for the PD research prototype."""


def main() -> None:
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from vllm.entrypoints.launchers.api_server import entry

    original_build_app = entry.build_app

    def build_app(*args, **kwargs):
        app = original_build_app(*args, **kwargs)

        @app.post("/_pd/kv/discard")
        async def discard_kv(request: Request):
            engine = request.app.state.engine_client
            if engine is None:
                return JSONResponse({"status": "engine_not_ready"}, status_code=503)
            await engine.collective_rpc("discard", args=(("kv_cache",),))
            return {"status": "kv_cache_discarded", "weights_discarded": False}

        return app

    entry.build_app = build_app
    entry.main()
