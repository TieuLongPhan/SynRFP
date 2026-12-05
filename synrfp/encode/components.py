"""Construct the tokenizer and sketch used by the Python encoding entry points."""

from typing import Optional, Sequence

from synrfp.sketchers.cw_sketch import CWSketch
from synrfp.sketchers.minhash_sketch import MinHashSketch
from synrfp.sketchers.parity_fold import ParityFold
from synrfp.sketchers.srp_sketch import SRPSketch
from synrfp.tokenizers.base import BaseTokenizer
from synrfp.tokenizers.map import MAPTokenizer
from synrfp.tokenizers.morgan import MorganTokenizer
from synrfp.tokenizers.nauty import NautyTokenizer
from synrfp.tokenizers.path import PathTokenizer
from synrfp.tokenizers.wl import WLTokenizer

from .engine import SynRFP

_TOKENIZERS = {
    "wl": WLTokenizer,
    "nauty": NautyTokenizer,
    "morgan": MorganTokenizer,
    "path": PathTokenizer,
    "map": MAPTokenizer,
}
_PRESET_MODES = {"classification": "delta", "regression": "delta_union"}


def resolve_encoding(
    bits: int | None, mode: str | None, sketch: str, preset: str | None
) -> tuple[int, str]:
    """Resolve the bit budget and side combination for any bit-vector encoder."""
    if preset is not None and preset not in _PRESET_MODES:
        raise ValueError(
            f"Unknown preset: {preset!r} (choose 'classification' or 'regression')"
        )
    if bits is None:
        bits = 1024 if preset is None else 2048
    if mode is None:
        mode = "delta" if preset is None else _PRESET_MODES[preset]
    if mode not in ("delta", "union", "delta_union"):
        raise ValueError(
            f"Unknown mode: {mode!r} (choose 'delta', 'union', or 'delta_union')"
        )
    if mode == "delta_union":
        if sketch.lower() != "parity":
            raise ValueError("mode='delta_union' requires sketch='parity'")
        if not isinstance(bits, int) or bits <= 0 or bits % 2:
            raise ValueError("mode='delta_union' requires a positive even bit length")
    return bits, mode


def make_tokenizer(
    name: str,
    node_attrs: Optional[Sequence[str]],
    edge_attrs: Optional[Sequence[str]],
) -> BaseTokenizer:
    """Resolve a public tokenizer name with the requested graph attributes."""
    try:
        tokenizer = _TOKENIZERS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown tokenizer: {name!r} "
            "(choose 'wl', 'nauty', 'morgan', 'path' or 'map')"
        ) from None
    return tokenizer(node_attrs=node_attrs, edge_attrs=edge_attrs)


def make_engine(
    tokenizer: Optional[BaseTokenizer],
    radius: int,
    *,
    sketch: str,
    bits: int,
    m: Optional[int],
    seed: int,
    bbit: int,
) -> SynRFP:
    """Configure the same sketch for graph and precomputed-count inputs."""
    name = sketch.lower()
    if name in ("minhash", "cw") and m is None:
        if bits % (2**bbit):
            raise ValueError(f"bits={bits} must be divisible by 2**bbit={2**bbit}")
        m = bits // (2**bbit)

    if name == "parity":
        return SynRFP(tokenizer, radius, sketch=ParityFold(bits=bits, seed=seed))
    if name == "minhash":
        return SynRFP(tokenizer, radius, sketch=MinHashSketch(m=m, seed=seed))
    if name == "cw":
        return SynRFP(tokenizer, radius, weighted_sketch=CWSketch(m=m, seed=seed))
    if name == "srp":
        return SynRFP(
            tokenizer,
            radius,
            weighted_sketch=SRPSketch(m=bits, seed=seed, normalize=True),
        )
    raise ValueError(
        f"Unknown sketch: {sketch!r} (choose 'parity', 'minhash', 'cw', or 'srp')"
    )
