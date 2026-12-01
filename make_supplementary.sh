#!/usr/bin/env bash
# Build the supplementary code-and-data package.
#
# Includes tracked and untracked-but-not-ignored files, excluding the
# proprietary Sales assets, generated output, interpreter/editor caches (see
# .gitignore), redundant ensemble checkpoints not loaded by any experiment, and
# this script itself (it is packaging infrastructure, of no use to a reviewer).
#
# Run this from the repository root.
#
# Usage:  ./make_supplementary.sh [output.zip]
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -e .git ]; then
  echo "ERROR: $(pwd) is not the repository root." >&2
  echo "       Run ./make_supplementary.sh from the repository root instead." >&2
  exit 1
fi

OUT="${1:-supplementary.zip}"
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT

git ls-files --cached --others --exclude-standard \
  | while IFS= read -r f; do
      case "$f" in
        Deep_Switching_State_Space_Model/results/checkpoints/*/best_model*.tar)
          continue
          ;;
        make_supplementary.sh)
          continue
          ;;
      esac
      [ -f "$f" ] && [ "$f" != "${OUT#./}" ] && printf '%s\n' "$f"
    done > "$LIST"

# An empty list means `zip` would abort with an unhelpful "Nothing to do!".
if [ ! -s "$LIST" ]; then
  echo "ERROR: no files selected -- refusing to build an empty package." >&2
  echo "       'git ls-files --cached --others --exclude-standard' returned nothing" >&2
  echo "       in $(pwd).  Is this directory gitignored?" >&2
  exit 1
fi

# Fail loudly rather than shipping anything confidential.
if grep -qi 'sales' "$LIST"; then
  echo "ERROR: the file list contains 'Sales' entries; refusing to build." >&2
  grep -i 'sales' "$LIST" >&2
  exit 1
fi

# Submission-safety check for email addresses and local home-directory paths.
IDENTIFYING_PATTERN='(^|[^[:alnum:]._%+-])[[:alnum:]._%+-]+@[[:alnum:].-]+\.[[:alpha:]]{2,}|/[U]sers/'
LEAKS="$(while IFS= read -r f; do
  if grep -Iq . "$f" && grep -Eiq "$IDENTIFYING_PATTERN" "$f"; then
    printf '%s\n' "$f"
  fi
done < "$LIST")"
if [ -n "$LEAKS" ]; then
  echo "ERROR: possible identifying content in:" >&2
  echo "$LEAKS" >&2
  exit 1
fi

rm -f -- "$OUT"
zip -q "$OUT" -@ < "$LIST"
echo "Wrote $OUT ($(du -h "$OUT" | cut -f1), $(wc -l < "$LIST" | tr -d ' ') files)"
