# IEEE conference paper

`main.tex` is the paper in IEEE's conference template (IEEEtran, two columns), with five sections: Introduction, Literature Review, Proposed Methodology, Experimental Results, Conclusion.

| File | Content |
|---|---|
| `main.tex` | the paper |
| `refs.bib` | references (each checked against the publisher or an official record) |
| `figures/` | Fig. 1 QUEST-Net, Fig. 2 model comparison, Fig. 3 ratings vs written sentiment (PDF for LaTeX, PNG for preview) |
| `make_figures.py` | regenerates the figures from `results/` and the private `output/` files: `python paper/make_figures.py` |

## Compile on Overleaf

1. On [overleaf.com](https://www.overleaf.com), choose **New Project → Upload Project** and upload a zip of this folder (`main.tex`, `refs.bib`, `figures/`).
2. Overleaf already has `IEEEtran`; press **Recompile**.
3. Share the project with co-authors through Overleaf's **Share** button.

## Before submission

- Fill in the author block (names, order and e-mail addresses; `TODO` in `main.tex`).
- Check the conference's page limit and template version; most IEEE conferences allow 6 pages, with extra pages for a fee.
- Read every cited paper and confirm it supports its sentence.
- Keep the generative-AI disclosure in the Acknowledgment: IEEE requires it.
- Every number comes from `results/*.csv` or `output/`. If a result changes, update the text, the tables and `make_figures.py` together.
