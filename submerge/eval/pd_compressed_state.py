"""Versioned, non-pickle payloads for compressed PD state transfer."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import torch

from ..serving.schema import token_ids_sha256

MAGIC = b"SMPCPD1\0"
MAX_HEADER_BYTES = 16 * 2**20
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32}


def encode_state(metadata: dict, tensors: dict[str, torch.Tensor]) -> bytes:
    header = dict(metadata)
    header["format"] = "submerge_pd_compressed_state_v1"
    header["tensors"] = {}
    body = bytearray()
    for name, tensor in sorted(tensors.items()):
        dtype_name = next((name for name, dtype in DTYPES.items() if tensor.dtype == dtype), None)
        if dtype_name is None:
            raise ValueError("compressed PD tensors must use BF16, FP32 or int32 storage")
        value = tensor.detach().to("cpu").contiguous()
        if not value.numel():
            raw = b""
        elif value.dtype == torch.bfloat16:
            raw = value.view(torch.uint8).numpy().tobytes()
        else:
            raw = value.numpy().tobytes(order="C")
        header["tensors"][name] = {
            "shape": list(value.shape), "dtype": dtype_name,
            "offset": len(body), "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        body.extend(raw)
    encoded_header = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    if len(encoded_header) > MAX_HEADER_BYTES:
        raise ValueError("compressed PD header is too large")
    return MAGIC + struct.pack(">I", len(encoded_header)) + encoded_header + body


def decode_state(payload: bytes) -> tuple[dict, dict[str, torch.Tensor]]:
    if len(payload) < len(MAGIC) + 4 or not payload.startswith(MAGIC):
        raise ValueError("invalid compressed PD payload magic")
    offset = len(MAGIC)
    header_bytes = struct.unpack(">I", payload[offset:offset + 4])[0]
    if header_bytes > MAX_HEADER_BYTES:
        raise ValueError("compressed PD header is too large")
    offset += 4
    header = json.loads(payload[offset:offset + header_bytes])
    if header.get("format") != "submerge_pd_compressed_state_v1":
        raise ValueError("unsupported compressed PD payload version")
    offset += header_bytes
    body = memoryview(payload)[offset:]
    tensors = {}
    for name, record in header.get("tensors", {}).items():
        start = int(record["offset"])
        nbytes = int(record["nbytes"])
        raw = bytes(body[start:start + nbytes])
        if len(raw) != nbytes or hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"compressed PD tensor integrity failure: {name}")
        dtype = DTYPES.get(record["dtype"])
        if dtype is None or nbytes % dtype.itemsize:
            raise ValueError("unsupported compressed PD tensor dtype")
        if nbytes == 0:
            tensor = torch.empty(record["shape"], dtype=dtype)
            tensors[name] = tensor
            continue
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype)
        tensor = tensor.reshape(record["shape"]).clone()
        tensors[name] = tensor
    return header, tensors


def write_producer_layer(directory: str, layer_idx: int, token_ids,
                         compressor) -> dict:
    submitted_tokens = [int(token) for token in token_ids]
    cached_tokens = int(compressor.n_tokens)
    if not submitted_tokens or cached_tokens not in (len(submitted_tokens), len(submitted_tokens) - 1):
        raise ValueError("producer export requires all but at most the final PD prompt token")
    tokens = submitted_tokens[:cached_tokens]
    metadata = {
        "layer_idx": int(layer_idx), "prompt_token_ids": tokens,
        "prompt_tokens": len(tokens), "content_hash": token_ids_sha256(tokens),
        "submitted_prompt_tokens": len(submitted_tokens),
        "trailing_tokens_on_consumer": len(submitted_tokens) - cached_tokens,
        "rank_k": int(compressor.key_basis.shape[-1]),
        "rank_v": int(compressor.value_basis_used.shape[-1]),
        "representation": "independent_pre_rope_svd",
    }
    tensors = {"key_basis": compressor.key_basis,
               "value_basis": compressor.value_basis_used}
    if compressor.residual_k is not None or compressor.residual_v is not None:
        raise NotImplementedError("cohort residual export requires the cohort PD protocol")
    payload = encode_state(metadata, tensors)
    path = Path(directory) / f"layer_{int(layer_idx)}.pdstate"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return {"layer_idx": int(layer_idx), "payload_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def write_latent_layer(directory: str, layer_idx: int, token_ids, compressor) -> None:
    if compressor.latent_store is None:
        raise ValueError("latent audit requires a pooled compressor")
    tokens = [int(token) for token in token_ids]
    z_k, z_v = compressor.latent_store.reconstruct()
    z_k = z_k[:, :len(tokens)].contiguous()
    z_v = z_v[:, :len(tokens)].contiguous()
    metadata = {"layer_idx": int(layer_idx), "prompt_token_ids": tokens,
                "prompt_tokens": len(tokens), "content_hash": token_ids_sha256(tokens)}
    payload = encode_state(metadata, {"z_k": z_k, "z_v": z_v})
    path = Path(directory) / f"layer_{int(layer_idx)}.latentstate"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def compare_latent_directories(producer: str, consumer: str) -> dict:
    producer_paths = sorted(Path(producer).glob("layer_*.latentstate"))
    consumer_paths = sorted(Path(consumer).glob("layer_*.latentstate"))
    if not producer_paths or len(producer_paths) != len(consumer_paths):
        raise ValueError("producer/consumer latent audit layer counts differ")
    layers = []
    for left, right in zip(producer_paths, consumer_paths):
        left_header, left_tensors = decode_state(left.read_bytes())
        right_header, right_tensors = decode_state(right.read_bytes())
        if left_header["layer_idx"] != right_header["layer_idx"] \
                or left_header["content_hash"] != right_header["content_hash"]:
            raise ValueError("latent audit prompt or layer identity mismatch")
        exact = all(torch.equal(left_tensors[name], right_tensors[name])
                    for name in ("z_k", "z_v"))
        layers.append({"layer_idx": left_header["layer_idx"], "exact": exact,
                       "tokens": left_header["prompt_tokens"]})
    return {"status": "latent_transfer_exact" if all(row["exact"] for row in layers)
            else "latent_transfer_mismatch", "layers": layers}


def bundle_producer_layers(directory: str, expected_prompt_tokens: int | None = None) -> bytes:
    paths = sorted(Path(directory).glob("layer_*.pdstate"))
    if not paths:
        raise ValueError("no producer compressed layers are available")
    metadata = None
    tensors = {}
    layers = []
    for path in paths:
        layer_header, layer_tensors = decode_state(path.read_bytes())
        layer = int(layer_header["layer_idx"])
        if metadata is None:
            metadata = {key: value for key, value in layer_header.items()
                        if key not in ("format", "tensors", "layer_idx")}
            metadata["representation"] = "independent_pre_rope_svd_bundle"
        for key in ("prompt_token_ids", "prompt_tokens", "content_hash"):
            if metadata[key] != layer_header[key]:
                raise ValueError("producer layers disagree about prompt identity")
        for name, tensor in layer_tensors.items():
            tensors[f"layer_{layer}.{name}"] = tensor
        layers.append(layer)
    if expected_prompt_tokens is not None:
        if expected_prompt_tokens not in (metadata["prompt_tokens"], metadata["prompt_tokens"] + 1):
            raise ValueError("actual prefill response and cached prompt lengths disagree")
        metadata["submitted_prompt_tokens"] = int(expected_prompt_tokens)
        metadata["trailing_tokens_on_consumer"] = int(expected_prompt_tokens) - metadata["prompt_tokens"]
    metadata["layers"] = layers
    return encode_state(metadata, tensors)


def install_consumer_payload(path: str, payload: bytes) -> dict:
    header, _ = decode_state(payload)
    if header.get("representation") not in ("independent_pre_rope_svd_bundle",
                                             "packed_submerge_cohort_bundle_v1"):
        raise ValueError("consumer expects an independent-SVD or packed-cohort PD bundle")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    return {"status": "compressed_pd_payload_installed", "payload_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(), "layers": header["layers"]}


def read_consumer_layer(path: str, layer_idx: int, device) -> tuple[dict, dict[str, torch.Tensor]]:
    header, tensors = decode_state(Path(path).read_bytes())
    if int(layer_idx) not in header.get("layers", []):
        raise ValueError(f"compressed PD payload lacks layer {layer_idx}")
    prefix = f"layer_{int(layer_idx)}."
    selected = {name[len(prefix):]: tensor.to(device) for name, tensor in tensors.items()
                if name.startswith(prefix)}
    if set(selected) != {"key_basis", "value_basis"}:
        raise ValueError(f"incomplete compressed PD state for layer {layer_idx}")
    return header, selected
