#!/usr/bin/env bash
# Rebuild the course report from any working directory.
set -euo pipefail
cd -- "$(dirname -- "$0")"

texbin="../../.local/texlive/bin/x86_64-linux"
if [[ -x "$texbin/latexmk" ]]; then
    export PATH="$PWD/$texbin:$PATH"
fi
if ! command -v latexmk >/dev/null || ! command -v pdflatex >/dev/null; then
    echo "Install TeX Live with latexmk and pdfLaTeX. See docs/final/BUILD.md." >&2
    exit 1
fi

case "${1:-}" in
    --extended|"") ;;
    *) echo "Usage: $0 [--extended]" >&2; exit 2 ;;
esac
out=../tmp/build
mkdir -p "$out"
latexmk -pdf -outdir="$out" -interaction=nonstopmode -halt-on-error -file-line-error extended.tex
if grep -E 'There were undefined (references|citations)|multiply defined labels' "$out/extended.log"; then
    echo "Fix unresolved citations or references in $out/extended.log before exporting." >&2
    exit 1
fi
cp "$out/extended.pdf" ../final_report_revised.pdf
echo "Created docs/final_report_revised.pdf"
