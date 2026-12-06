# Synthetic test paper

**Everything in this directory is fabricated for testing.** The method ("WarmStart-KD"), the experiments and every number were invented to exercise the pipeline end to end. None of it reports real research, and generated papers built from it must not be circulated as if it did.

The topic sits in a real, well-published area (knowledge distillation for small vision transformers) so the literature review agent has real papers to find, while the method itself is fictional.

## Contents

- `raw_materials/idea_sparse.md`: problem, hypothesis and method sketch.
- `raw_materials/experimental_log.md`: setup, three result tables and observations. The numbers are internally consistent, so the plotting agent has data for a bar chart, a line plot and a method diagram.
- `raw_materials/figures/`: one pre-rendered figure plus `info.json`, used when running without the plotting agent.
- `make_figure.py`: regenerates `figures/accuracy_vs_epochs.png` from the numbers in the log.

## Usage

```bash
python paper_writing_cli.py \
  --raw_materials_dir tests/fixtures/synthetic_paper/raw_materials \
  --latex_template_dir templates/iclr2025 \
  --output_dir ./paper_output_synthetic \
  --research_cutoff 2024-11
```

Add `--use_plotting true` to have the plotting agent generate figures instead of using the provided one.

Regenerate the figure with:

```bash
uv run --with matplotlib tests/fixtures/synthetic_paper/make_figure.py
```
