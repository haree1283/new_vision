#!/bin/bash
# Point a copied 23_classes_v13 dataset at its new location (run once after copying it to a new machine).
#
# The dataset from the training PC stores absolute paths in three places:
#   train.txt (one full image path per line), data.yaml (path:), gates/*/data.yaml (path:)
# This script replaces the old folder with the new one everywhere and checks the result.
#
# Usage (from the repo root):
#   bash scripts/setup_dataset.sh                      # dataset in ./datasets/23_classes_v13
#   bash scripts/setup_dataset.sh /data/23_classes_v13 # dataset somewhere else
set -euo pipefail

DS="${1:-datasets/23_classes_v13}"
[ -d "$DS" ] || { echo "ERROR: dataset folder '$DS' not found. Copy it there first (see TRAINING.md step 3)."; exit 1; }
NEW="$(cd "$DS" && pwd)"

for f in data.yaml train.txt images/train images/val images/test labels; do
  [ -e "$NEW/$f" ] || { echo "ERROR: $NEW/$f is missing - is this the 23_classes_v13 dataset?"; exit 1; }
done

OLD="$(grep -m1 '^path:' "$NEW/data.yaml" | sed 's/^path:[[:space:]]*//')"
echo "old dataset folder: $OLD"
echo "new dataset folder: $NEW"

if [ "$OLD" != "$NEW" ]; then
  [ -f "$NEW/train.txt.orig" ] || cp "$NEW/train.txt" "$NEW/train.txt.orig"   # backup, once
  # '|' as sed delimiter: the paths contain '/' and spaces but no '|'
  sed -i "s|$OLD|$NEW|g" "$NEW/train.txt"
  sed -i "s|^path:.*|path: $NEW|" "$NEW/data.yaml"
  for g in "$NEW"/gates/*/data.yaml; do
    [ -f "$g" ] && sed -i "s|^path:.*|path: $(dirname "$g")|" "$g"
  done
else
  echo "paths already point here, nothing to rewrite"
fi

# checks
left=$(grep -c "$OLD" "$NEW/train.txt" || true)
[ "$OLD" = "$NEW" ] || [ "$left" -eq 0 ] || { echo "ERROR: $left lines in train.txt still use the old path"; exit 1; }
first="$(head -1 "$NEW/train.txt")"
[ -f "$first" ] || { echo "ERROR: first image in train.txt not found: $first"; exit 1; }
missing=$(head -2000 "$NEW/train.txt" | while read -r p; do [ -f "$p" ] || echo x; done | wc -l)
[ "$missing" -eq 0 ] || { echo "ERROR: $missing of the first 2000 train images are missing - was the copy complete?"; exit 1; }

echo
echo "OK"
echo "  train.txt lines : $(wc -l < "$NEW/train.txt")"
echo "  val images      : $(find "$NEW/images/val" -type f | wc -l)"
echo "  test images     : $(find "$NEW/images/test" -type f | wc -l)"
for g in "$NEW"/gates/*/; do
  [ -d "$g" ] && echo "  gate $(basename "$g") : $(find "$g/images" -type f | wc -l) images"
done
echo
echo "Next: python3 scripts/train.py --start v12   (or --start v13, see TRAINING.md)"
