#!/bin/sh
# Builds the ICML-format paper and copies it to ../PAPER.pdf (needs a LaTeX install with latexmk).
cd "$(dirname "$0")" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex && cp main.pdf ../PAPER.pdf
