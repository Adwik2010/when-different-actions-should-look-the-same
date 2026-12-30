# PDF build record

The release was built from `main.tex` with the unmodified ICLR 2027 review files. The template automatically adds review language. This is an AI-generated, unsubmitted research manuscript.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The clean build used latexmk 4.90 and pdfLaTeX with BibTeX. It produced 16 pages. Pages 1–8 contain the main text, pages 9–10 contain the disclosure, reproducibility statement and 16 references, and pages 11–16 contain the appendices.

The final log has no missing citations, undefined references, missing glyphs or overfull boxes. All fonts are embedded. The paper includes five figures and seven tables. The [source notes](SOURCES.md) distinguish primary-source checks from a bibliographic check based on a publisher abstract. The original build logs remain local because TeX records absolute machine paths.

Scientific limitations include numerical certificates in floating point, conditional layout intervals, few matches, a ceiling effect and the use of archived counts for the earlier navigation runs. There has been no human authorship or scientific sign-off on this AI-generated text.
