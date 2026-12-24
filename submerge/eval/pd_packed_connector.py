"""NIXL pull connector compatibility for packed-cohort GDN-only transfer."""
from __future__ import annotations

import json
import os
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import NixlPullConnector
from vllm.v1.kv_cache_interface import AttentionSpec


class PackedNixlConnector(NixlPullConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        if role != KVConnectorRole.WORKER:
            return
        worker = self.connector_worker
        if any(issubclass(spec, AttentionSpec) for spec in worker._group_spec_types):
            raise RuntimeError("packed cohort expects attention groups to be disabled")
        if vllm_config.parallel_config.tensor_parallel_size != 1 \
                or vllm_config.parallel_config.decode_context_parallel_size != 1:
            raise NotImplementedError("packed GDN-only compatibility requires TP=DCP=1")
        worker._group_spec_types = (*worker._group_spec_types, AttentionSpec)
        output = os.environ.get("SUBMERGE_PD_TRANSFER_AUDIT")
        if output:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "event": "gdn_only_fa_metadata_compatibility",
                    "reason": "NIXL _build_fa_remote requires an attention type; TP=DCP=1",
                    "attention_payload_enabled": False}) + "\n")
