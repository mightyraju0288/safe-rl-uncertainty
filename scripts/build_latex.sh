#!/usr/bin/env bash
# Compile paper/main.tex and slides/slides.tex with pdfLaTeX (+ BibTeX for the paper).
# Windows: MiKTeX installed with `winget install --id MiKTeX.MiKTeX -e --scope user --silent`
#          and `initexmf --set-config-value="[MPM]AutoInstall=1"` (missing packages install on first use).
# Linux/macOS: any TeX Live with pdflatex + bibtex on PATH.
# Usage: bash scripts/build_latex.sh            -> paper/main.pdf, slides/slides.pdf; exit 1 if either has a LaTeX error
set -uo pipefail
cd "$(dirname "$0")/.."
MT="${LOCALAPPDATA:-}/Programs/MiKTeX/miktex/bin/x64"
if command -v pdflatex >/dev/null 2>&1; then PDF=pdflatex; BIB=bibtex; else PDF="$MT/pdflatex.exe"; BIB="$MT/bibtex.exe"; fi
ok=0
P=main; S=slides
(cd paper && "$PDF" -interaction=nonstopmode -halt-on-error $P.tex >/dev/null 2>&1; "$BIB" $P >/dev/null 2>&1
 "$PDF" -interaction=nonstopmode $P.tex >/dev/null 2>&1; "$PDF" -interaction=nonstopmode -halt-on-error $P.tex >/dev/null 2>&1) || ok=1
(cd slides && "$PDF" -interaction=nonstopmode $S.tex >/dev/null 2>&1; "$PDF" -interaction=nonstopmode -halt-on-error $S.tex >/dev/null 2>&1) || ok=1
for f in paper/$P.log slides/$S.log; do
  echo "== $f: $(grep -c '^!' $f) errors, $(grep -c 'Overfull' $f) overfull boxes, $(grep -c 'undefined' $f) undefined refs/cites | $(grep 'Output written' $f)"
done
exit $ok
