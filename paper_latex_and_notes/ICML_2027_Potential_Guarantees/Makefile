LATEXMK := PATH="/usr/local/texlive/2024/bin/universal-darwin:$$PATH" latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=_build

.PHONY: all venue arxiv clean

all: venue arxiv

venue:
	$(LATEXMK) 00_main_icml_2027.tex
	cp _build/00_main_icml_2027.pdf 00_main_icml_2027.pdf

arxiv:
	$(LATEXMK) 00_main_arxiv.tex
	cp _build/00_main_arxiv.pdf 00_main_arxiv.pdf

clean:
	rm -rf _build
