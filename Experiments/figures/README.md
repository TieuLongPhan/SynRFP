# Manuscript figures

- [Main figures](main/) contains the seven PDFs used in the main text, including the two panels of Figure 1.
- [Supplementary figures](si/) contains 22 PDFs, with subfolders for the [benchmark](si/benchmark/) and [locality](si/locality/) plots.
- [Python sources](code/) contains statistical analyses, table summaries, Matplotlib plotting scripts and shared styles.

The LaTeX manuscript and TikZ sources are in the [manuscript repository](https://github.com/tieulongphan8995/synrfp_paper).

## Rebuild the PDFs

From the root of a SynRFP checkout with its Git history, install the pinned analysis environment and choose a new output directory.

```bash
figure_env=$(mktemp -d)
git show 2c0d4515:paper/code/requirements-lock.txt > "$figure_env/requirements-lock.txt"
git show 2c0d4515:paper/code/analysis-requirements-lock.txt > "$figure_env/analysis-requirements-lock.txt"
python -m pip install -e . -r "$figure_env/analysis-requirements-lock.txt"
python Experiments/figures/reproduce.py --output /tmp/synrfp-figure-replay
```

The runner reads pinned inputs and saved benchmark scores from Git and checks the published Mech31k input checksum. It renders all 29 PDFs into `main/` and `si/` inside the chosen output directory. Model fitting is unnecessary.

Some individual analysis scripts take inputs from the original study workspaces. The [experiment index](../README.md) describes those protocols and the benchmark releases.
