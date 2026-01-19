"""
Utilities for quantizing and loading HunFlair2 models.

Older iterations of this project exposed helpers from additional
modules (``quant_utils`` / ``quantized_loader``). Those files are not
part of the current tree, so we keep the imports optional to avoid
ImportError whenever the package is used for its CLI modules only.
"""

from __future__ import annotations

__all__: list[str] = []

try:  # pragma: no cover - optional dependency
    from .quant_utils import (  # type: ignore[attr-defined]
        Int4LinearCPU,
        cast_to_fp16,
        find_transformer_backbones,
        quantize_to_int8,
        quantize_transformers_to_int4,
        quantize_transformers_to_int4_gpu,
        quantize_transformers_to_int8_gpu,
    )

    __all__.extend(
        [
            "quantize_to_int8",
            "cast_to_fp16",
            "quantize_transformers_to_int4",
            "Int4LinearCPU",
            "quantize_transformers_to_int8_gpu",
            "quantize_transformers_to_int4_gpu",
            "find_transformer_backbones",
        ]
    )
except ModuleNotFoundError:
    pass

try:  # pragma: no cover - optional dependency
    from .quantized_loader import (  # type: ignore[attr-defined]
        load_quantized_tagger,
        maybe_load_quantized_tagger,
    )

    __all__.extend(
        [
            "load_quantized_tagger",
            "maybe_load_quantized_tagger",
        ]
    )
except ModuleNotFoundError:
    pass
