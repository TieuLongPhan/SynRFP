# Reproduce the SynRFP paper

This guide follows the manuscript *How chemical context shapes the performance of reaction fingerprints* and its supplement at manuscript revision `6e94be8`. Start in the root of this SynRFP checkout with its Git history. The figure scripts use pinned results from that history.

## Rebuild figures and tables from released scores

```bash
python -m pip install -e . -r paper/code/analysis-requirements-lock.txt
python -m Experiments.synrfp_exp.releases --verify
python paper/reproduce.py all --output /tmp/synrfp-paper
```

The reproduction command uses saved data and fit scores by default. It writes the regenerated figures, TeX fragments, analysis tables and a checksum receipt to a new directory. The figure output can be copied into a manuscript checkout for its LaTeX build.

| Section argument | Manuscript coverage | Data and analysis |
| --- | --- | --- |
| `locality` | Figure 1 and Figures S1, S2, S27, S28, S30 and S32 | Mech31k, [per-reaction bounds](data/locality/) and [schematic scripts](code/schematics/) |
| `recording` | Figure 2 and Figures S8–S9 | [Recording study](../Experiments/studies/representation/96_balance_effect/), [frozen external comparison](data/external_sources/) and [training-fold policy replay](data/selection_replay/) |
| `benchmark` | Figure 3 and Figures S3–S7, S10–S20, S29 and S31 | [Benchmark generator](code/figures/generate_refresh.py), [corrected factorial](../Experiments/releases/56_factorial_refresh/PROTOCOL.md), [main comparison](../Experiments/releases/65_default_optimal/PROTOCOL.md) and [specialist references](../Experiments/releases/72_completed_references/) |
| `attribution` | Figure 4 and Figures S21–S23 | [Attribution and exact-delta controls](../Experiments/studies/yield/73_context_attribution/), [width controls](data/width_control/) and [sensitivity study](code/studies/attribution/) |
| `targets` | Figure 5 and Figures S25–S26 | [QuantumPioneer and EnzymeMap study](../Experiments/studies/representation/74_context_dependence/) and [paired target-test generator](code/figures/generate_target_dependence.py) |
| `ranking` | Figure 6 and Figure S24 | [Alcohol-ranking script](code/studies/condition_ranking/run.py) and [released holdout results](data/condition_ranking/) |
| `tables` | Standalone supplementary tables | [Table generators](code/tables/). The earlier steps also regenerate their own tables. The manually typeset summary tables use the same released data. |

Run one section by replacing `all` with its argument. Use a new output directory for each invocation.

## Recompute directly from source inputs

Historical refits use the [original experiment layouts](../Experiments/README.md#original-workstation-runs) at the revisions specified by their runbooks.

- **Mech31k locality.** Run `python -m paper.code.studies.locality.run --output /tmp/synrfp-locality`. This recomputes the signed-surplus occurrence bounds for 31,673 reactions from the checksum-verified mapped source and compares individual rows and summaries to the release. Use `--jobs 4` to parallelize the calculation.
- **Alcohol condition ranking.** The [ranking script](code/studies/condition_ranking/run.py) records the source CSV URL and hash, the pinned SynRFP encoder and the assay-specific [dependency versions](code/studies/condition_ranking/requirements.txt). For a future refit, use that environment and pass the pinned assay CSV explicitly with `python paper/reproduce.py ranking --refit-ranking /path/to/smiles.csv --output /tmp/synrfp-ranking`. The command compares the resulting predictions, regret and summary with the three released CSVs.
- **Yield attribution.** The [E1 protocol](../Experiments/studies/yield/73_context_attribution/README.md) includes source reconstruction and separate `--check-only` commands for the input and model plan. Its [exact-delta protocol](../Experiments/studies/yield/73_context_attribution/EXACT_DELTA_PROTOCOL.md) specifies the paired-holdout study in Figure 4.
- **Other refits.** The [experiment inventory](../Experiments/releases/110_release_inventory/publication_metadata/inventory_v1/experiments.csv) records the code and result commits, runner paths and split provenance for the benchmark and follow-up studies. The [inventory notes](../Experiments/releases/110_release_inventory/publication_metadata/inventory_v1/inventory_note.md) identify workstation inputs, selectors and environment records still needed for exact training replay. The [experiment index](../Experiments/README.md) lists the retained runners and results by task.

## README workflow illustration

The [editable TikZ source](../doc/figure/synrfp.tex) follows the manuscript's reaction and bit-channel example. To regenerate the [README and Sphinx image](../doc/figure/synrfp.png), run the following from the repository root with pdfLaTeX, TikZ, the standalone LaTeX package and Poppler.

```bash
figure_build=$(mktemp -d)
pdflatex -halt-on-error -output-directory "$figure_build" doc/figure/synrfp.tex
pdftoppm -r 300 -png -singlefile "$figure_build/synrfp.pdf" doc/figure/synrfp
```
