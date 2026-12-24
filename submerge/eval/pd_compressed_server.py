"""vLLM API entry with measured independent-SVD PD side-channel transfer."""
import json
import os
from pathlib import Path


def main() -> None:
    from fastapi import Request, Response
    from fastapi.responses import JSONResponse
    from vllm.entrypoints.launchers.api_server import entry

    from .pd_compressed_state import bundle_producer_layers, install_consumer_payload
    from .vllm_submerge_model import register_submerge_model

    register_submerge_model()
    original_build_app = entry.build_app

    def build_app(*args, **kwargs):
        app = original_build_app(*args, **kwargs)

        @app.post("/_pd/compressed/export")
        async def export_compressed_state():
            directory = os.environ.get("SUBMERGE_PD_EXPORT_DIR")
            cohort_directory = os.environ.get("SUBMERGE_PD_COHORT_EXPORT_DIR")
            if not directory and not cohort_directory:
                return JSONResponse({"status": "export_not_enabled"}, status_code=503)
            try:
                expected = os.environ.get("SUBMERGE_PD_EXPECTED_PROMPT_TOKENS")
                if cohort_directory:
                    from .pd_cohort_state import bundle_cohort_layers
                    expected_value = json.loads(expected) if expected and expected.startswith("[") \
                        else int(expected)
                    payload = bundle_cohort_layers(cohort_directory, expected_value)
                else:
                    payload = bundle_producer_layers(
                        directory, int(expected) if expected is not None else None)
            except (ValueError, OSError) as exc:
                return JSONResponse({"status": "export_failed", "error": str(exc)},
                                    status_code=409)
            return Response(content=payload, media_type="application/octet-stream")

        @app.post("/_pd/compressed/import")
        async def import_compressed_state(request: Request):
            destination = os.environ.get("SUBMERGE_PD_IMPORT_FILE")
            if not destination:
                return JSONResponse({"status": "import_not_enabled"}, status_code=503)
            payload = await request.body()
            max_payload = int(os.environ.get("SUBMERGE_PD_MAX_PAYLOAD_BYTES", 64 * 2**20))
            if max_payload <= 0 or max_payload > 256 * 2**20:
                raise ValueError("invalid configured PD payload limit")
            if not payload or len(payload) > max_payload:
                return JSONResponse({"status": "invalid_payload_size"}, status_code=413)
            try:
                result = install_consumer_payload(destination, payload)
            except (ValueError, OSError) as exc:
                return JSONResponse({"status": "import_failed", "error": str(exc)},
                                    status_code=400)
            Path(destination + ".receipt.json").write_text(json.dumps(result, indent=2) + "\n")
            return result

        return app

    entry.build_app = build_app
    entry.main()
