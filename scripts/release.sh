#!/usr/bin/env bash
# Release a version of Nary from the dev repo.
#   bash scripts/release.sh 0.2.2
# Run from the dev repo (nary-ocr-dev). It expects the public clone next to it in
# ../nary-ocr-public, and the gh and hf commands to be signed in.
# Steps: checks -> tag dev repo -> snapshot to the public repo (no dev history) -> tag and
# GitHub release -> Space -> model card. It stops at the first error; run it again after fixing.
set -euo pipefail

V="${1:?usage: bash scripts/release.sh 0.2.2}"
TAG="v$V"
DEV="$(cd "$(dirname "$0")/.." && pwd)"
PUB="${PUBLIC_REPO:-$DEV/../nary-ocr-public}"
SPACE="${SPACE_REPO:-Mongkolek10/nary-ocr}"
MODEL="${MODEL_REPO:-Nary-ocr/nary-ocr-small}"
cd "$DEV"

echo "== 1/6 checks"
grep -q "^version = \"$V\"" pyproject.toml || { echo "pyproject.toml is not version $V"; exit 1; }
grep -q "__version__ = \"$V\"" src/nary/__init__.py || { echo "src/nary/__init__.py is not $V"; exit 1; }
grep -q "^## $TAG" CHANGELOG.md || { echo "CHANGELOG.md has no '## $TAG' section"; exit 1; }
grep -q "@$TAG" space/requirements.txt || { echo "space/requirements.txt does not pin @$TAG"; exit 1; }
if grep -n "KHOB_L2_\|TBD_" docs/MODEL_CARD.md CHANGELOG.md space/app.py; then echo "fill in the TBD_ / KHOB_L2_ placeholders above first"; exit 1; fi
READER_DIR="${READER:-}"          # set READER=<exported reader folder> to upload a new reader (model files at the top)
if [ -n "$READER_DIR" ]; then
  for f in model.onnx model.int8.onnx nary.json vocab.json; do [ -f "$READER_DIR/$f" ] || { echo "$READER_DIR/$f missing"; exit 1; }; done
  grep -q '"calibration"' "$READER_DIR/nary.json" || { echo "$READER_DIR/nary.json has no calibration (scripts/calibrate.py fit --write)"; exit 1; }
fi
PHOTO_DET="${PHOTO_DETECTOR:-}"   # set PHOTO_DETECTOR=<onnx folder> to upload a photo detector as detector_photo/
LAYOUT_DIR="${LAYOUT:-}"          # set LAYOUT=<onnx folder> to upload a layout detector as layout/
if [ -n "$LAYOUT_DIR" ]; then
  for f in layout.onnx layout.json; do [ -f "$LAYOUT_DIR/$f" ] || { echo "$LAYOUT_DIR/$f missing"; exit 1; }; done
fi
FORMULA_DIR="${FORMULA:-}"        # set FORMULA=<onnx folder> to upload a formula reader as formula/
if [ -n "$FORMULA_DIR" ]; then
  for f in formula.json encoder.onnx step.onnx; do [ -f "$FORMULA_DIR/$f" ] || { echo "$FORMULA_DIR/$f missing"; exit 1; }; done
fi
[ -z "$(git status --porcelain)" ] || { echo "commit your changes first (git status is not clean)"; exit 1; }
if grep -rIlE "hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}" \
     --exclude-dir=.git --exclude-dir=.venv --exclude-dir=data --exclude-dir=outputs . ; then
  echo "the files above look like they hold a token; remove it first"; exit 1
fi
pytest -q
[ -d "$PUB/.git" ] || { echo "no public clone at $PUB"; exit 1; }
[ -z "$(git -C "$PUB" status --porcelain)" ] || { echo "$PUB has uncommitted changes"; exit 1; }

echo "== 2/6 tag the dev repo"
git tag -a "$TAG" -m "Nary $TAG" 2>/dev/null || echo "(tag $TAG already exists in the dev repo)"
git push origin HEAD "$TAG"

echo "== 3/6 snapshot to the public repo"
git -C "$PUB" pull --ff-only
git -C "$PUB" rm -rq --ignore-unmatch .          # files deleted in dev disappear too
git archive HEAD | tar -x -C "$PUB"
git -C "$PUB" add -A
git -C "$PUB" commit -qm "Nary $TAG" || echo "(nothing changed in the public repo)"
git -C "$PUB" tag -a "$TAG" -m "Nary $TAG" 2>/dev/null || echo "(tag $TAG already exists in the public repo)"
git -C "$PUB" push origin HEAD "$TAG"

echo "== 4/6 GitHub release"
NOTES="$(awk -v t="## $TAG" '$0 ~ "^"t {on=1; next} on && /^## v/ {exit} on' CHANGELOG.md)"
(cd "$PUB" && gh release create "$TAG" --title "Nary $TAG" --notes "$NOTES") \
  || echo "(release $TAG exists already; edit it on GitHub if needed)"

echo "== 5/6 weights, Space ($SPACE)"
if [ -n "$READER_DIR" ]; then
  PREV="$(git describe --tags --abbrev=0 "$TAG^" 2>/dev/null || true)"
  [ -n "$PREV" ] && { hf repos tag create "$MODEL" "$PREV" 2>/dev/null || echo "(Hub tag $PREV exists already)"; }
  STAGE="$(mktemp -d)"
  cp "$READER_DIR"/model.onnx "$READER_DIR"/model.int8.onnx "$READER_DIR"/nary.json "$READER_DIR"/vocab.json "$STAGE"/
  hf upload "$MODEL" "$STAGE" . --commit-message "Reader for $TAG"
  rm -rf "$STAGE"
fi
if [ -n "$PHOTO_DET" ] && [ -f "$PHOTO_DET/detect.onnx" ]; then
  hf upload "$MODEL" "$PHOTO_DET" detector_photo --include detect.onnx --include detect.json \
    --commit-message "Photo detector for $TAG"
fi
if [ -n "$LAYOUT_DIR" ]; then
  hf upload "$MODEL" "$LAYOUT_DIR" layout --include layout.onnx --include layout.json \
    --commit-message "Layout detector for $TAG"
fi
if [ -n "$FORMULA_DIR" ]; then
  hf upload "$MODEL" "$FORMULA_DIR" formula --include formula.json --include encoder.onnx --include step.onnx \
    --commit-message "Formula reader for $TAG"
fi
hf upload "$SPACE" space . --repo-type space --commit-message "Nary $TAG"

echo "== 6/6 model card ($MODEL)"
hf upload "$MODEL" docs/MODEL_CARD.md README.md --commit-message "Model card for $TAG"
hf repos tag create "$MODEL" "$TAG" 2>/dev/null || echo "(Hub tag $TAG exists already)"

echo "Done: $TAG. Check https://huggingface.co/spaces/$SPACE after it rebuilds (2-5 min)."
