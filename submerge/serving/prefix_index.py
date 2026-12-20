"""Token-prefix index; PrefixMatch cost fields are scheduling sentinels, not measured times."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .schema import PrefixMatch, PromptEnvelope


@dataclass(frozen=True)
class _PrefixEntry:
    entry_id: str
    state_handle: str
    state_version: int


class TokenPrefixIndex:
    def __init__(self, block_size: int = 16):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self._blocks = {}

    @staticmethod
    def _digest(token_ids) -> bytes:
        return hashlib.sha256(json.dumps(list(token_ids), separators=(",", ":")).encode()).digest()

    def _chains(self, envelope: PromptEnvelope):
        previous = b""
        tokens = envelope.prompt_token_ids
        for end in range(self.block_size, len(tokens) + 1, self.block_size):
            previous = hashlib.sha256(previous + self._digest(
                tokens[end - self.block_size:end])).digest()
            yield envelope.compatibility_key, previous, end

    def register(self, envelope: PromptEnvelope, entry) -> None:
        value = _PrefixEntry(entry.entry_id, entry.state_handle, entry.state_version)
        for domain, digest, _ in self._chains(envelope):
            self._blocks.setdefault((domain, digest), value)

    def clear(self) -> None:
        self._blocks.clear()

    def match(self, envelope: PromptEnvelope) -> PrefixMatch | None:
        best = None
        for domain, digest, end in self._chains(envelope):
            entry = self._blocks.get((domain, digest))
            if entry is not None and (best is None or end > best.reused_prefix_tokens):
                best = PrefixMatch(entry.entry_id, entry.state_handle, entry.state_version, end,
                                   estimated_load_ms=0.0, estimated_recompute_ms=1.0)
        return best
