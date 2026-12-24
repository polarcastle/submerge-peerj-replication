"""Explicit paged storage for per-request latent K/V tensors."""
from __future__ import annotations

import torch


class LatentBacking:
    def __init__(self, backing: torch.Tensor, *, block_size: int, num_heads: int,
                 rank_k: int, rank_v: int, dtype: torch.dtype = torch.bfloat16):
        if backing.ndim == 0 or backing.numel() == 0:
            raise ValueError("latent backing must be non-empty")
        if backing.ndim != 4 and not backing.is_contiguous():
            raise ValueError("latent backing must be contiguous")
        if min(block_size, num_heads, rank_k, rank_v) <= 0:
            raise ValueError("latent backing dimensions must be positive")
        if dtype != torch.bfloat16:
            raise ValueError("the initial latent backing protocol requires BF16")
        self.block_size = block_size
        self.num_heads = num_heads
        self.rank_k = rank_k
        self.rank_v = rank_v
        self.dtype = dtype
        if backing.ndim == 4:
            if backing.dtype != dtype or backing.shape[1] != num_heads \
                    or backing.shape[2] != block_size \
                    or backing.shape[3] != rank_k + rank_v:
                raise ValueError("native cache view differs from the latent layout")
            self.num_blocks = backing.shape[0]
            self.page_bytes = block_size * num_heads * (rank_k + rank_v) * dtype.itemsize
            self.k_cache = backing[..., :rank_k].transpose(1, 2)
            self.v_cache = backing[..., rank_k:].transpose(1, 2)
            self.logical_view_bytes = backing.numel() * backing.element_size()
            self.strided_span_bytes = (sum((size - 1) * abs(stride) for size, stride in
                                           zip(backing.shape, backing.stride())) + 1
                                      ) * backing.element_size()
            return
        self.page_bytes = block_size * num_heads * (rank_k + rank_v) * dtype.itemsize
        num_blocks = backing.numel() * backing.element_size() // self.page_bytes
        if num_blocks <= 0:
            raise ValueError("backing tensor is smaller than one latent page")
        if backing.numel() * backing.element_size() % self.page_bytes:
            raise ValueError("backing tensor size must be an integer number of latent pages")
        self.num_blocks = num_blocks
        raw = backing.reshape(-1).view(torch.uint8)
        k_bytes = num_blocks * block_size * num_heads * rank_k * dtype.itemsize
        v_bytes = num_blocks * block_size * num_heads * rank_v * dtype.itemsize
        self.k_cache = raw[:k_bytes].view(dtype).view(
            num_blocks, block_size, num_heads, rank_k)
        self.v_cache = raw[k_bytes:k_bytes + v_bytes].view(dtype).view(
            num_blocks, block_size, num_heads, rank_v)
        self.logical_view_bytes = k_bytes + v_bytes
        self.strided_span_bytes = backing.numel() * backing.element_size()

    def writer(self, block_ids) -> "PooledLatentStore":
        return PooledLatentStore(self, block_ids)


class PooledLatentStore:
    def __init__(self, backing: LatentBacking, block_ids):
        self.backing = backing
        self.n_tokens = 0
        self.rank_k = None
        self.rank_v = None
        self.set_block_ids(block_ids)

    def set_block_ids(self, block_ids) -> None:
        if isinstance(block_ids, torch.Tensor):
            block_ids = block_ids.detach().cpu().tolist()
        self.block_ids = tuple(int(block) for block in block_ids)
        if any(block < 0 or block >= self.backing.num_blocks for block in self.block_ids):
            raise ValueError("latent block ID is outside the backing store")

    def write_prefill(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if self.n_tokens:
            raise RuntimeError("prefill cannot overwrite an active latent request")
        if key.ndim != 3 or value.ndim != 3 or key.shape[:2] != value.shape[:2] \
                or key.shape[1] <= 0:
            raise ValueError("latent prefill expects matching [heads, tokens, rank] pairs")
        self._write(key, self.backing.k_cache, 0)
        self._write(value, self.backing.v_cache, 0)
        self.rank_k = key.shape[-1]
        self.rank_v = value.shape[-1]
        self.n_tokens = key.shape[1]

    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.shape[1] != 1 or value.shape[1] != 1 or key.shape[0] != value.shape[0]:
            raise ValueError("latent decode append requires one token and matching heads")
        if key.shape[-1] != self.rank_k or value.shape[-1] != self.rank_v:
            raise ValueError("decode rank differs from the prefill latent representation")
        self._write(key, self.backing.k_cache, self.n_tokens)
        self._write(value, self.backing.v_cache, self.n_tokens)
        self.n_tokens += 1

    def reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.n_tokens:
            raise RuntimeError("cannot reconstruct an empty latent request")
        return (self._read(self.backing.k_cache), self._read(self.backing.v_cache))

    def logical_bytes(self) -> int:
        return self.n_tokens * self.backing.num_heads * (
            (self.rank_k or 0) + (self.rank_v or 0)) * self.backing.dtype.itemsize

    def _write(self, tensor: torch.Tensor, cache: torch.Tensor, start: int) -> None:
        heads, tokens, rank = tensor.shape
        if heads != self.backing.num_heads or not 0 < rank <= cache.shape[-1]:
            raise ValueError("latent tensor shape differs from the backing layout")
        if start + tokens > len(self.block_ids) * self.backing.block_size:
            raise ValueError("request block table does not cover all latent tokens")
        for index, token in enumerate(range(start, start + tokens)):
            block_index, offset = divmod(token, self.backing.block_size)
            block = self.block_ids[block_index]
            cache[block, offset, :, :rank] = tensor[:, index].to(cache.dtype)

    def _read(self, cache: torch.Tensor) -> torch.Tensor:
        pieces = []
        remaining = self.n_tokens
        rank = self.rank_k if cache is self.backing.k_cache else self.rank_v
        for block in self.block_ids:
            if remaining <= 0:
                break
            count = min(remaining, self.backing.block_size)
            pieces.append(cache[block, :count, :, :rank].transpose(0, 1))
            remaining -= count
        if remaining:
            raise RuntimeError("latent block table changed during reconstruction")
        return torch.cat(pieces, dim=1)
