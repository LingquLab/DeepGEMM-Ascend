try:
    from .hc_prenorm import tf32_hc_prenorm_gemm as tf32_hc_prenorm_gemm
except ModuleNotFoundError as _exc:
    if _exc.name != 'tilelang' and not (_exc.name or '').startswith('tilelang.'):
        raise
    _tilelang_import_error = _exc

    def tf32_hc_prenorm_gemm(*args, **kwargs):
        raise ModuleNotFoundError(
            "tilelang is required for deep_gemm.tf32_hc_prenorm_gemm"
        ) from _tilelang_import_error
