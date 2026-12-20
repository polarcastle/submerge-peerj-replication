"""Shared seven-component logical-byte definitions for PyTorch and vLLM states."""

BYTE_COMPONENTS = ("shared_basis_amortized", "master_cache", "deltaC_factors",
                   "residual_delta", "residual_index", "value_latent", "private_value_basis")


def independent_svd_breakdown(compressor, *, shared_master: bool = False) -> dict[str, int]:
    total = int(compressor.num_bytes())
    private_value = 0
    if compressor.value_basis is None and compressor.value_basis_used is not None:
        private_value = compressor.value_basis_used.numel() * compressor.value_basis_used.element_size()
    shared = 0
    if shared_master and compressor.key_basis is not None:
        shared = compressor.key_basis.numel() * compressor.key_basis.element_size()
    output = {name: 0 for name in BYTE_COMPONENTS}
    output["shared_basis_amortized"] = int(shared)
    output["private_value_basis"] = int(private_value)
    output["master_cache"] = total - int(shared) - int(private_value)
    if sum(output.values()) != total:
        raise RuntimeError("independent/master seven-component accounting mismatch")
    return output


def merged_svd_breakdown(breakdown: dict) -> dict[str, int]:
    output = {name: 0 for name in BYTE_COMPONENTS}
    output.update({
        "deltaC_factors": int(breakdown["deltaC_factors"] + breakdown["tail_bytes"]),
        "residual_delta": int(breakdown["residual_delta"]),
        "residual_index": int(breakdown["residual_index"]),
        "value_latent": int(breakdown["value_latent"]),
        "private_value_basis": int(breakdown["private_value_basis"]),
    })
    return output
