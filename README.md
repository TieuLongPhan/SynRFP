# SynRFP: A Generic Graph-Based Framework for Mapping-Free Reaction Fingerprints

[![PyPI version](https://img.shields.io/pypi/v/synrfp.svg)](https://pypi.org/project/synrfp/)
[![Python Version](https://img.shields.io/pypi/pyversions/synrfp.svg)](https://pypi.org/project/synrfp/)
[![Release](https://img.shields.io/github/v/release/tieulongphan/synrfp.svg)](https://github.com/tieulongphan/synrfp/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/tieulongphan/synrfp/actions/workflows/test-and-lint.yml/badge.svg?branch=main)](https://github.com/tieulongphan/synrfp/actions/workflows/test-and-lint.yml)
[![Documentation Status](https://readthedocs.org/projects/synrfp/badge/?version=latest)](https://synrfp.readthedocs.io/en/latest/)
[![ZENODO](https://zenodo.org/badge/1032455620.svg)](https://doi.org/10.5281/zenodo.17563778)
[![Stars](https://img.shields.io/github/stars/tieulongphan/synrfp.svg?style=social&label=Star)](https://github.com/tieulongphan/synrfp/stargazers)

**SynRFP** computes fixed-length fingerprints from the molecular graphs on each side of a reaction. It extracts local tokens, combines their counts across sides and compresses the selected features into a bit vector.

$$\mathbf{f}_{\Theta,\omega,\Xi}(G \to H) = \mathcal{S}_{\Xi}\Bigl(\operatorname{Comb}_{\omega}\bigl(\Psi_{\Theta}(G),\, \Psi_{\Theta}(H)\bigr)\Bigr)$$

![SynRFP workflow](doc/figure/synrfp.png)

## Paper

The [experiment index](Experiments/README.md) provides the published benchmark scores and protocols. The [figure directory](Experiments/figures/README.md) contains the Python sources and PDFs for *How chemical context shapes the performance of reaction fingerprints*. The LaTeX manuscript and its TikZ sources are maintained in the [SynRFP manuscript repository](https://github.com/tieulongphan8995/synrfp_paper).

## Source guide

| To work on | Start here |
| --- | --- |
| Encode a reaction or reuse its token counts | [Python entry points](synrfp/encode/core.py), [batch encoding](synrfp/encode/batch.py) |
| Follow a fingerprint through the code | [Reaction parser](synrfp/graph/reaction.py) → [tokenizers](synrfp/tokenizers/) → [count combination](synrfp/encode/engine.py) → [sketchers](synrfp/sketchers/) |
| Inspect tokenizer and sketch construction | [Encoder components](synrfp/encode/components.py) |
| Find benchmark scores and protocols | [Experiment index](Experiments/README.md) |
| Test a change or build the API documentation | [Maintainer scripts](scripts/README.md), [unit tests](tests/), [Sphinx sources](doc/) |

## 🔬 Framework Architecture

SynRFP separates reaction featurization into three independent, pluggable stages:

```
                  ┌────────────────────────────────────────────────────────┐
                  │                    Reaction G ➔ H                      │
                  └───────────────┬────────────────────────┬───────────────┘
                                  │                        │
                          Reactants G                  Products H
                                  │                        │
                    ┌─────────────▼────────────┐ ┌─────────▼────────────┐
 1. EXTRACTION      │     Ψ_Θ(G) = C_G         │ │     Ψ_Θ(H) = C_H     │  Extract isomorphism-invariant
    (Subgraph)      │     Token Multiset       │ │     Token Multiset   │  neighborhoods / paths
                    └─────────────┬────────────┘ └─────────┬────────────┘
                                  │                        │
                                  └───────────┬────────────┘
                                              │
                    ┌─────────────────────────▼─────────────────────────┐
 2. COMBINATION     │   Comb_ω(C_G, C_H):                               │  Algebraic comparison
    (Pointwise)     │     • Δ = C_H - C_G  (Signed Net Change)          │  • Δ: preserves direction & cancels agents
                    │     • U = C_H + C_G  (Total Motif Abundance)      │  • U: encodes total structural context
                    └─────────────────────────┬─────────────────────────┘
                                              │
                    ┌─────────────────────────▼─────────────────────────┐
 3. SKETCHING       │   S_Ξ: Compression ➔ f ∈ {0, 1}^B                 │  Randomized compression
    (Locality-Hash) │     • ParityFold (XOR hashing)                    │  • b-bit MinHash (unweighted Jaccard)
                    │     • CWSketch (count-aware weighted Jaccard)     │  • SRP (Signed Random Projection)
                    └─────────────────────────┬─────────────────────────┘
                                              │
                                              ▼
                                 Fingerprint Vector f ∈ F
```

### 1. Subgraph Extractor ($\Psi_\Theta$)
Decomposes molecular graphs into discrete structural motifs:
- **`wl` (Weisfeiler–Lehman)**: Atom-centered radius-$r$ neighborhoods refined via 1D-WL color refinement (*recommended default*).
- **`morgan` (Morgan circular)**: Atom-centered circular environments across radii $0 \dots R$, mirroring extended-connectivity fingerprints.
- **`path` (Simple paths)**: Linear atom-bond sequences of lengths $m \le \ell \le L$ with lexicographical canonical orientation.
- **`nauty` (Canonical subgraphs)**: Exact canonical certificates for ego-subgraphs.
- **`map` (MinHashed Atom Pairs)**: Atom-pair style topological distance tokens.

### 2. Algebraic Combiner ($\operatorname{Comb}_\omega$)
Combines reactant ($C_G$) and product ($C_H$) token multisets:
- **Signed Delta ($\Delta = C_H - C_G$, `mode="delta"`)**: Encodes the net chemical change. Formed motifs have $\Delta > 0$, consumed motifs have $\Delta < 0$, and unchanged spectators have $\Delta = 0$. Sign-lifting ($\mathcal{C} \times \{+, -\}$) preserves directionality.
- **Total Count ($U = C_H + C_G$, `mode="union"`)**: Retains coarse molecular context across both reaction sides.
- **Delta + pooled context** (`mode="delta_union"`) concatenates two equal-width parity sketches, with signed delta first and pooled context second.

### 3. Sketcher ($\mathcal{S}_\Xi$)
Compresses sparse token summaries into fixed-length vectors:
- **`parity` (`ParityFold`)**: Deterministic XOR parity compression into compact $B$-bit fingerprints.
- **`minhash` (`MinHashSketch`)**: $m$-coordinate minwise hashing with $b$-bit encoding targeting unweighted Jaccard similarity.
- **`cw` (`CWSketch`)**: Consistent Weighted Sampling estimating weighted Jaccard similarity while preserving motif counts/multiplicities.
- **`srp` (`SRPSketch`)**: Signed Random Projection estimating cosine similarity.

---

## Published benchmark

The [seven-task comparison](Experiments/releases/65_default_optimal/publication_metadata/default_optimal_v1/README.md) evaluates classification, clustering, yield, activation barriers, feasibility, reagent prediction and condition prediction. The [factorial](Experiments/releases/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/README.md) compares 72 constructions at a fixed 2,048-bit budget. The [specialist reference release](Experiments/releases/72_completed_references/README.md) adds the completed yield, D-MPNN and SynCat comparisons.

The original shared benchmark reference uses WL, radius 2, parity folding, signed delta, 2,048 bits and seed 1. The factorial also evaluates two-channel fingerprints and uses unit weights for CWS after count combination. Its corrected Morgan rows use the [graph-native count implementation at revision 54cebc43](https://github.com/TieuLongPhan/SynRFP/blob/54cebc43c5814370c1be26220df76bbb1454f1fc/synrfp/tokenizers/morgan.py).

From this benchmark checkout, list the released data directories and verify their contents with Python 3.11+ and Git.

```bash
python -m Experiments.synrfp_exp.releases --verify
```

## ⚙️ Installation

### Requirements
- **Python**: `>= 3.11`

### Install from PyPI
```bash
# Standard installation
pip install synrfp

# With parallel batch encoding (joblib)
pip install "synrfp[parallel]"
```

### Install from Source (Development)
```bash
git clone https://github.com/TieuLongPhan/SynRFP.git
cd SynRFP
pip install -e ".[dev,parallel]"
```

Verify the installation:
```bash
python -c "import synrfp; print(synrfp.__version__)"
pytest
```

---

## 🚀 Quick Start & Usage Examples

### Task presets

Both presets use WL radius 2, parity folding, seed 1 and 2,048 total bits.
Classification uses signed delta. Regression uses 1,024 signed-delta bits
followed by 1,024 pooled-context bits.

```python
from synrfp import BatchEncoder, synrfp

reaction = "CCO>>CC=O"
classification_fp = synrfp(reaction, preset="classification")
regression_fp = synrfp(reaction, preset="regression")
regression_features = BatchEncoder.encode([reaction], preset="regression")
```

With no preset, the API defaults to 1,024-bit signed delta. Explicit settings
override preset defaults. `delta_union` uses parity folding and an even bit width.

### 1. One-Line Fingerprint Generation
Compute a fixed-length binary fingerprint directly from a reaction SMILES:

```python
from synrfp import synrfp

# WL radius 2, signed delta, 1,024-bit parity, with an explicit seed
bits = synrfp(
    "CCO>>C=C.O",
    tokenizer="wl",    # "wl", "morgan", "path", "nauty", "map"
    radius=2,          # neighborhood radius
    sketch="parity",   # "parity", "minhash", "cw", "srp"
    bits=1024,         # fingerprint bit length
    mode="delta",      # "delta", "union" or "delta_union"
    seed=42,
)

print(f"Fingerprint: {len(bits)} bits, {sum(bits)} active bits")
print("First 16 bits:", bits[:16])
```

### 2. High-Throughput Batch Encoding
Encode thousands of reactions efficiently using serial or parallel execution:

```python
from synrfp import BatchEncoder

reactions = [
    "CCO>>C=C.O",
    "CC(=O)O.OCC>>CC(=O)OCC.O",
    "CO.O[C@@H]1CCNC1.[C-]#[N+]CC(=O)OC>>[C-]#[N+]CC(=O)N1CC[C@@H](O)C1",
]

# Parallel encoding across CPU cores with memory chunking
encoder = BatchEncoder(
    tokenizer="wl",
    radius=2,
    sketch="parity",
    bits=1024,
    mode="delta",
    n_jobs=4,          # number of parallel workers
    batch_size=64,     # chunk size for streaming execution
)

fps = encoder.encode_many(reactions)
print("Encoded array shape:", fps.shape)  # (3, 1024)
```

### 3. Object-Oriented Engine & Interpretability
Inspect reactant/product token multisets, reaction directionality, and signed deltas:

```python
from synrfp import SynRFP
from synrfp.graph.reaction import Reaction
from synrfp.tokenizers.wl import WLTokenizer
from synrfp.sketchers.parity_fold import ParityFold

# 1. Parse reaction SMILES into graph structures
rxn = Reaction.from_rsmi("CCO>>C=C.O")

# 2. Build engine with explicit components
engine = SynRFP(
    tokenizer=WLTokenizer(),
    radius=2,
    sketch=ParityFold(bits=1024, seed=42),
)

# 3. Compute fingerprint result
res = engine.fingerprint(rxn.reactant, rxn.product, mode="delta")

# 4. Inspect extracted chemical information
print(f"Reactant motifs extracted: {len(res.tokens_R)}")
print(f"Product motifs extracted:  {len(res.tokens_P)}")
print(f"Net change motifs (Δ ≠ 0): {len(res.delta)}")

# Non-zero delta counts show formed (+) and cleaved (-) environments
sample_deltas = list(res.delta.items())[:5]
print("Sample signed tokens (motif_id -> change):", sample_deltas)

# Export to binary format
bits = res.to_binary()
```

### 4. Comparing Sketchers & Calculating Similarities
SynRFP provides specialized sketchers tailored to different similarity metrics:

```python
from synrfp import synrfp, tanimoto_bits

rxn1 = "CCO>>C=C.O"
rxn2 = "CCCO>>CC=C.O"

# ParityFold (compact XOR hashing)
fp_p1 = synrfp(rxn1, sketch="parity", bits=1024)
fp_p2 = synrfp(rxn2, sketch="parity", bits=1024)
print("ParityFold Tanimoto:", tanimoto_bits(fp_p1, fp_p2))

# MinHash (approximates unweighted Jaccard similarity between token sets)
fp_mh1 = synrfp(rxn1, sketch="minhash", bits=1024)
fp_mh2 = synrfp(rxn2, sketch="minhash", bits=1024)
print("MinHash Tanimoto:   ", tanimoto_bits(fp_mh1, fp_mh2))

# Consistent Weighted Sampling (CWS) (preserves motif counts and multiplicities)
fp_cw1 = synrfp(rxn1, sketch="cw", bits=1024)
fp_cw2 = synrfp(rxn2, sketch="cw", bits=1024)
print("CWS Tanimoto:       ", tanimoto_bits(fp_cw1, fp_cw2))
```

### 5. Rapid Hyperparameter Sweeps with Precomputed Tokens
Reuse extracted tokens across multiple sketchers and bit lengths without re-tokenizing:

```python
from collections import Counter
from synrfp.encode.core import fingerprint_from_tokens

# Extract or supply token multisets
tokens_R = Counter({1001: 2, 1002: 1, 1005: 3})
tokens_P = Counter({1001: 1, 1003: 1, 1005: 3})

# Sweep representations instantly
fp_512  = fingerprint_from_tokens(tokens_R, tokens_P, bits=512,  sketch="parity")
fp_1024 = fingerprint_from_tokens(tokens_R, tokens_P, bits=1024, sketch="parity")
fp_cw   = fingerprint_from_tokens(tokens_R, tokens_P, bits=1024, sketch="cw")
```

### 6. Machine Learning Integration (scikit-learn)
Train a fast classifier directly on SynRFP bit vectors:

```python
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import matthews_corrcoef, classification_report
from synrfp import BatchEncoder

# Encode reactions
X = BatchEncoder.encode(reactions, preset="classification")
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train an illustrative classifier
clf = MLPClassifier(hidden_layer_sizes=(512,), max_iter=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("Test MCC:", matthews_corrcoef(y_test, y_pred))
```

---

## 📖 API Parameters Summary

Parameters for single-reaction and batch encoding are listed below.

| Parameter | Type | Default | Options / Description |
| :--- | :--- | :--- | :--- |
| `tokenizer` | `str` | `"wl"` | Subgraph extractor: `"wl"`, `"morgan"`, `"path"`, `"nauty"`, `"map"`. |
| `radius` | `int` | `2` | Context radius or refinement iterations (used by WL, Morgan, Nauty). |
| `sketch` | `str` | `"parity"` | Compression scheme: `"parity"` (ParityFold), `"minhash"` (MinHash), `"cw"` (CWSketch), `"srp"` (Signed Random Projection). |
| `preset` | `str` or `None` | `None` | `"classification"` or `"regression"` supplies the default width and side combination. |
| `bits` | `int` or `None` | `None` | Total bit width. Omit for 1,024 bits or the preset’s 2,048 bits. |
| `mode` | `str` or `None` | `None` | `"delta"` (signed net change), `"union"` (pooled counts), or `"delta_union"` (two parity blocks). Omit for the preset’s mode or `"delta"`. |
| `seed` | `int` | `1` | Hash randomization seed for reproducible sketching. |
| `agents` | `str` | `"both"` | Treatment of spectator agents written in SMILES: `"both"` (cancels in delta), `"reactants"`, or `"drop"`. |
| `bbit` | `int` | `2` | Bits per sample for $b$-bit minwise hashing in MinHash/CWS (single-reaction API). |
| `n_jobs` | `int` | `1` | Number of parallel worker threads/processes (`BatchEncoder` only). |
| `batch_size`| `int` | `None` | Chunk size for streaming memory management (`BatchEncoder` only). |

---

## 📜 Citation

The [Zenodo record for SynRFP v0.0.3](https://doi.org/10.5281/zenodo.17563778) supplies the software citation. Analyses using the seven-task benchmark should also identify [result revision `37cc5e64`](https://github.com/TieuLongPhan/SynRFP/tree/37cc5e64e6345696592d807a9c3cde5d13426a6e).

```bibtex
@software{phan2025synrfp,
  author    = {Phan, Tieu Long},
  title     = {{TieuLongPhan/SynRFP}: Prepare release v.0.0.3},
  year      = {2025},
  publisher = {Zenodo},
  version   = {v0.0.3},
  doi       = {10.5281/zenodo.17563778}
}
```

---

## 👥 Authors & Acknowledgments

- **Tieu-Long Phan** ([GitHub](https://github.com/tieulongphan), [Website](https://tieulongphan.github.io/)) — Leipzig University & University of Southern Denmark
- **Richard Golnik** — Leipzig University
- **Phuoc-Chung Van Nguyen** — University of Medicine and Pharmacy at Ho Chi Minh City
- **Thomas Gatter** — Leipzig University
- **Peter F. Stadler** — Leipzig University, MPI MIS, University of Vienna, Santa Fe Institute

This project has received funding from the European Union's Horizon Europe Doctoral Network programme under the Marie Skłodowska-Curie grant agreement No **101072930** ([TACsy](https://tacsy.eu/) — Training Alliance for Computational systems chemistry).

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
