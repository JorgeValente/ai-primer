#!/bin/sh
# Make PDFs from the primer. Usage: scripts/build-pdf.sh [lang ...]   (default: all languages)
# Needs: pandoc, Node.js with Playwright (Chromium), and an emoji font for the icons.
set -eu
cd "$(dirname "$0")/.."
langs=${*:-$(for d in */; do [ -f "$d/llm-primer.md" ] && basename "$d"; done)}
for l in $langs; do
  pandoc "$l/llm-primer.md" -f gfm -t html5 -s --metadata title="How modern AI (LLMs) works: a primer" \
    --metadata lang="$l" -c scripts/pdf.css --embed-resources -o "/tmp/llm-primer-$l.html"
  node scripts/md2pdf.js "/tmp/llm-primer-$l.html" "$l/llm-primer.pdf"
  echo "built $l/llm-primer.pdf"
done
