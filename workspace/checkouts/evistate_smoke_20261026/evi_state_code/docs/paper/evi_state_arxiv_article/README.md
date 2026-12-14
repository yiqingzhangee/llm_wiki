# EviState arXiv manuscript

This folder contains the English, single-column LaTeX version of the EviState technical report.

## Files

- `paper.tex`: self-contained manuscript, including references and three English TikZ figures.
- `paper.pdf`: compiled manuscript.
- `arxiv.sty`: single-column preprint style from [`kourgeorge/arxiv-style`](https://github.com/kourgeorge/arxiv-style), mirrored by the GitCode repository supplied with the task.
- `ARXIV_STYLE_LICENSE.txt`: license for the style file.

## Build

With Tectonic:

```bash
tectonic paper.tex
```

With a standard TeX Live installation:

```bash
xelatex paper.tex
xelatex paper.tex
```

The bibliography is embedded in `paper.tex`, so arXiv submission does not require a BibTeX run.

## Before submission

Replace `Anonymous Authors` with the final author and affiliation block. Review the six internal-document references before external distribution.

## Source handling

The source Lark document was read without modification. The English prose follows the Humanizer v3.1.0 editing rules: claims, numbers, equations, and citations are preserved; staged openings, inflated language, forced contrasts, decorative formatting, and repetitive sentence shapes are removed.
