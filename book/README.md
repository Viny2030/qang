# The qang book (Quarto)

Quarto books share one chapter numbering. The active editions are declared in `tools/langs.py`; French is a structural
pilot with aligned section numbers and draft prose, while Italian and Portuguese remain planned:

- `book/es/` — *Computación, información y física cuántica en el espacio qang* (Spanish)
- `book/en/` — *Quantum Computing, Information and Physics in qang Space* (English)
- `book/fr/` — *Calcul, information et physique quantique dans l'espace qang* (French pilot)

Each active edition has a master index (`INDICE_MAESTRO_<LANG>.md`). `tools/make_book_skeleton.py` rebuilds each
`_quarto.yml` from it and creates any missing chapter as a draft; it never overwrites a chapter that exists.
`tools/make_book_landing.py` regenerates the cards in `book/index.html` from the same registry.

## Publishing (automatic)

`.github/workflows/book.yml` runs on every push to `main` that touches `book/`: it renders every enabled book as HTML,
PDF and Word with Quarto and TinyTeX, adds the landing page `book/index.html`, and replaces the `gh-pages` branch with
that site only (`force_orphan`). The site is https://viny2030.github.io/qang/ (Spanish at `es/`, English at `en/`,
French at `fr/`); each book has a download button for PDF and Word (`qang-libro-es.pdf/.docx`,
`qang-book-en.pdf/.docx`, `qang-livre-fr.pdf/.docx`).

Write the chapters in `main` only. Never commit to `gh-pages` by hand: the workflow overwrites it, and a manual commit
can publish files that must stay private.

## Rendering locally or on Posit Cloud

On Posit Cloud (Quarto is preinstalled), after cloning the repository:

```bash
cd book/es && quarto render
```

The site is written to `book/es/_book/`. The PDF needs a LaTeX installation (`quarto install tinytex`).

The chapters contain no executable cells (code is shown, not run), so rendering needs Quarto only, not Python.
