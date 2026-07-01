# Manuscript (Elsevier `elsarticle` template)

LaTeX source for the WREN journal paper.

## Files
- `main.tex` — manuscript (Elsevier `elsarticle` document class).
- `references.bib` — bibliography (only verifiable, canonical references).

## Build

Requires a TeX distribution (TeX Live / MiKTeX); `elsarticle` ships with both.

```bash
cd paper
pdflatex main
bibtex   main
pdflatex main
pdflatex main
```

This produces `main.pdf`. Alternatively use `latexmk -pdf main`.

## Notes
- The author/affiliation block and the target journal in `main.tex` are
  placeholders — fill them in before submission.
- The forecasting metrics in Table 1 are produced from the released pipeline on
  the project data (see the repository `README.md` and
  `notebooks/WREN_pipeline.ipynb`). The values were obtained on an 80/20 split of
  the 163 NDMI sequences with masked, in-field evaluation.
- This is a preprint-style single-column build (`preprint` option). For the
  double-column Elsevier look, change the class options to
  `\documentclass[final,5p,times]{elsarticle}`.
