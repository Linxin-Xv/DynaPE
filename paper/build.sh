#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -z "${ICLR_DIR:-}" ]; then
    tmp=$(mktemp -d)
    git clone -q https://github.com/ICLR/Master-Template.git "$tmp/template"
    git -C "$tmp/template" checkout -q 46ed6f4c6cef5b175dde23639e77d44c3463b230
    ICLR_DIR=$tmp/template/iclr2027
fi
export TEXINPUTS="$ICLR_DIR:"
for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error DynaPE.tex
done
