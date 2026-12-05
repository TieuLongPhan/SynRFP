# synrfp/encode/core.py
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from synrfp.graph.reaction import Reaction
from synrfp.utils import signature_to_bits
from .components import make_engine, make_tokenizer, resolve_encoding
from .engine import SynRFP
from .result import SynRFPResult

__all__ = ["synrfp", "fingerprint_from_tokens", "SynRFP"]


def synrfp(
    rsmi: str,
    *,
    tokenizer: str = "wl",
    radius: int = 2,
    sketch: str = "parity",
    bits: int | None = None,
    m: Optional[int] = None,
    seed: int = 1,
    mode: str | None = None,
    node_attrs: Optional[Sequence[str]] = None,
    edge_attrs: Optional[Sequence[str]] = None,
    bbit: int = 2,
    fold: str = "bbit",
    agents: str = "both",
    preset: str | None = None,
) -> List[int]:
    """
    Convert a reaction SMILES (RSMI) into a binary fingerprint bit-vector.

    Internally:

    - A tokenizer (WL, Nauty, Morgan, Path, MAP) converts each side into
      multiset tokens.
    - ``mode`` selects signed delta (P−R), pooled counts (R+P), or both.
    - A sketcher (parity, minhash, cw, srp) converts the token set/weights into
      a fixed-size sketch.
    - The sketch is finally mapped into a binary vector of length ``bits``.

    :param rsmi: Reaction SMILES, e.g. ``"CCO>>C=C.O"``.
    :type rsmi: str
    :param tokenizer: ``"wl"`` (Weisfeiler–Lehman), ``"nauty"`` (canonical
        ego-subgraph labels), ``"morgan"`` (ECFP-style neighbourhoods),
        ``"path"`` (bond paths) or ``"map"``.
    :type tokenizer: str
    :param radius: Neighbourhood radius for the tokenizer (ignored where not
        applicable).
    :type radius: int
    :param sketch: ``"parity"`` (parity folding), ``"minhash"`` (MinHash),
        ``"cw"`` (consistent weighted sampling) or ``"srp"`` (signed random
        projection, cosine-oriented).
    :type sketch: str
    :param bits: Total fingerprint width. Omit for 1,024 bits or for the
        preset's 2,048 bits.
    :type bits: int | None
    :param m: Number of MinHash/CWS samples. ``None`` sets
        ``m = bits // 2**bbit`` so that the b-bit encoding fills exactly
        ``bits`` positions. SRP always uses ``m = bits`` (one sign per bit).
    :type m: Optional[int]
    :param seed: Hash seed of the sketch.
    :type seed: int
    :param mode: ``"delta"`` (signed difference P−R), ``"union"`` (pooled
        counts R+P), or ``"delta_union"`` (two equal parity blocks in that
        order). Omit to use the preset's mode or ``"delta"``.
    :type mode: str | None
    :param node_attrs: Node attribute names passed to the tokenizer
        (e.g. ``["element"]``).
    :type node_attrs: Optional[Sequence[str]]
    :param edge_attrs: Edge attribute names passed to the tokenizer
        (e.g. ``["order"]``).
    :type edge_attrs: Optional[Sequence[str]]
    :param bbit: Bits per signature sample for the b-bit encoding of
        MinHash/CWS.
    :type bbit: int
    :param fold: Signature-to-bits mapping, ``"bbit"`` or ``"mod"`` (legacy).
    :type fold: str
    :param agents: Placement of agents in ``reactants>agents>products``:
        ``"both"``, ``"reactants"`` or ``"drop"``; see
        :meth:`synrfp.graph.reaction.Reaction.from_rsmi`.
    :type agents: str
    :param preset: ``"classification"`` uses signed delta and ``"regression"``
        uses equal signed-delta and pooled blocks. Both use the standard WL
        radius-2, parity and seed-1 settings with 2,048 total bits. Explicit
        encoder arguments override preset defaults.
    :type preset: str | None
    :return: Fingerprint as a list of 0/1 bits of length ``bits``.
    :rtype: List[int]
    :raises ValueError: If the encoder settings are invalid or incompatible.
    :raises RuntimeError: If an optional dependency (e.g. ``datasketch``) is
        missing.
    """
    bits, mode = resolve_encoding(bits, mode, sketch, preset)
    channel_bits, channel_mode = _first_channel(bits, mode)
    tokenizer_obj = make_tokenizer(tokenizer, node_attrs, edge_attrs)
    engine = make_engine(
        tokenizer_obj,
        radius,
        sketch=sketch,
        bits=channel_bits,
        m=m,
        seed=seed,
        bbit=bbit,
    )

    parsed = Reaction.from_rsmi(rsmi, agents=agents)
    if isinstance(parsed, Reaction):
        reactant_G, product_G = parsed.reactant, parsed.product
    else:
        reactant_G, product_G = parsed  # type: ignore[assignment]

    res: SynRFPResult = engine.fingerprint(
        reactant_G,
        product_G,
        mode=channel_mode,
        node_attrs=node_attrs,
        edge_attrs=edge_attrs,
    )

    return _finish_encoding(engine, res, mode, sketch.lower(), bits, fold)


def fingerprint_from_tokens(
    tokens_R,
    tokens_P,
    *,
    sketch: str = "parity",
    bits: int | None = None,
    m: Optional[int] = None,
    seed: int = 1,
    mode: str | None = None,
    bbit: int = 2,
    fold: str = "bbit",
    preset: str | None = None,
) -> np.ndarray:
    """
    Bit fingerprint from precomputed side token counts.

    Gives the same result as :func:`synrfp` for the same tokens, without
    re-tokenizing. Intended for experiments that sweep sketch settings.

    :param tokens_R: Reactant-side token counts (``collections.Counter``).
    :param tokens_P: Product-side token counts (``collections.Counter``).
    :param mode: Side combination, including ``"delta_union"`` for parity.
    :type mode: str | None
    :param bits: Total fingerprint width, including both blocks in a composite.
    :type bits: int | None
    :param preset: ``"classification"`` or ``"regression"`` supplies the
        default width and side combination for the supplied token counts.
    :type preset: str | None
    :return: ``uint8`` array of length ``bits``.
    :rtype: numpy.ndarray
    """
    bits, mode = resolve_encoding(bits, mode, sketch, preset)
    channel_bits, channel_mode = _first_channel(bits, mode)
    engine = make_engine(
        None, 0, sketch=sketch, bits=channel_bits, m=m, seed=seed, bbit=bbit
    )
    res = engine.fingerprint_from_tokens(tokens_R, tokens_P, mode=channel_mode)
    bits_out = _finish_encoding(engine, res, mode, sketch.lower(), bits, fold)
    return np.asarray(bits_out, dtype=np.uint8)


def _first_channel(bits: int, mode: str) -> tuple[int, str]:
    return (bits // 2, "delta") if mode == "delta_union" else (bits, mode)


def _finish_encoding(
    engine: SynRFP, res: SynRFPResult, mode: str, sketch: str, bits: int, fold: str
) -> List[int]:
    if mode == "delta_union":
        pooled = engine.fingerprint_from_tokens(
            res.tokens_R, res.tokens_P, mode="union"
        )
        return res.to_binary() + pooled.to_binary()
    return _to_bits(res, sketch, bits, fold)


def _to_bits(res: SynRFPResult, sketch_lower: str, bits: int, fold: str) -> List[int]:
    """Convert an engine result to a 0/1 list of length ``bits``."""
    if sketch_lower == "parity":
        return res.to_binary()
    sig = res.as_array()
    if sketch_lower == "srp":
        return (np.asarray(sig) > 0).astype(np.uint8).tolist()
    return signature_to_bits(sig, bits, method=fold)
