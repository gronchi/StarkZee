# StarkZee documentation

The [theory manual](manual.pdf) is built from [manual.tex](manual.tex) and
[atomic_api.tex](atomic_api.tex). The [HTML documentation sources](source/index.rst)
include the quickstart, API reference, and runnable examples.
See [review.md](review.md) for the manual's consistency review and validation limits.

From the repository root, build the PDF with Python, pdfLaTeX, and Biber:

```console
python docs/build_manual.py
```

The build checks cross-references before replacing `docs/manual.pdf`.
The atomic-data chapter includes excerpts from
[atomic_api_and_stark_maps.py](../examples/atomic_api_and_stark_maps.py).
Run that script to regenerate its figures.

Build the HTML documentation with:

```console
python -m pip install -r docs/requirements.txt
python -m sphinx -b html docs/source docs/_build/html
```

Both editions use [references.bib](references.bib). After editing the canonical
[bibliography registry](../starkzee/data/bibliography.json), run
`python scripts/generate_bibtex.py` to regenerate it.
