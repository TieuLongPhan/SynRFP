# Manuscript figures

- [Main figures](main/) contains the seven PDFs used in the main text, including the two panels of Figure 1.
- [Supplementary figures](si/) contains 22 PDFs, with subfolders for the [benchmark](si/benchmark/) and [locality](si/locality/) plots.
- [Python sources](code/) contains the statistical analyses, Matplotlib scripts and shared [plot style](code/style.py).

The LaTeX manuscript and schematic generators are in the [manuscript repository](https://github.com/tieulongphan8995/synrfp_paper). Manuscript tables are maintained by hand.

## Rebuild the PDFs

From the root of a SynRFP checkout with its Git history, install the pinned analysis environment and choose a new output directory.

```bash
figure_env=$(mktemp -d)
git show 2c0d4515:paper/code/requirements-lock.txt > "$figure_env/requirements-lock.txt"
git show 2c0d4515:paper/code/analysis-requirements-lock.txt > "$figure_env/analysis-requirements-lock.txt"
python -m pip install -e . -r "$figure_env/analysis-requirements-lock.txt"
python Experiments/figures/reproduce.py --output /tmp/synrfp-figure-replay
```

The runner rebuilds 22 PDFs from the [saved paper inputs](../data/paper/) and pinned benchmark scores. It includes the seven checked-in schematic PDFs so the output has the full `main/` and `si/` collection. Use the manuscript runner to redraw the schematics. Both replays use saved results.

Some individual analysis scripts take inputs from the original study workspaces. The [experiment index](../README.md) describes those protocols and the benchmark releases.
