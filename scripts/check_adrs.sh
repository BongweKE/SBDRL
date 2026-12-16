#!/usr/bin/env bash
# Enforce ADR numbering + MADR frontmatter in docs/adrs/. See docs/adrs/README.md.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DIR=docs/adrs
[ -d "$DIR" ] || { echo "no $DIR"; exit 0; }
expected=1
for f in "$DIR"/[0-9][0-9][0-9][0-9]-*.md; do
  [ -e "$f" ] || continue
  n=$(basename "$f" | cut -c1-4)
  want=$(printf "%04d" "$expected")
  [ "$n" = "$want" ] || { echo "ADR numbering gap: expected $want got $f"; exit 1; }
  grep -q '^# ADR-' "$f" || { echo "$f missing '# ADR-' title"; exit 1; }
  grep -q '^- \*\*Status:\*\*' "$f" || { echo "$f missing Status frontmatter"; exit 1; }
  grep -q '^- \*\*Date:\*\*' "$f" || { echo "$f missing Date frontmatter"; exit 1; }
  expected=$((expected+1))
done
# index lists every ADR
idx="$DIR/README.md"
for f in "$DIR"/[0-9][0-9][0-9][0-9]-*.md; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  grep -q "$b" "$idx" || { echo "$idx does not list $b"; exit 1; }
done
echo "ADR check OK ($((expected-1)) ADRs)"
