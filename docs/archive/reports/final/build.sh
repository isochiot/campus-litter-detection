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

entry=report
target=final_report
case "${1:-}" in
    --extended) entry=extended; target=final_report_extended ;;
    "") ;;
    *) echo "Usage: $0 [--extended]" >&2; exit 2 ;;
esac
mkdir -p build
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error -file-line-error "$entry.tex"
if grep -E 'There were undefined (references|citations)|multiply defined labels' "build/$entry.log"; then
    echo "Fix unresolved citations or references in build/$entry.log before exporting." >&2
    exit 1
fi
cp "build/$entry.pdf" "../$target.pdf"
echo "Created docs/$target.pdf"
