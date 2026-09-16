#!/usr/bin/env bash
# Checks existing weights; never starts training.
set -euo pipefail
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORIGINAL_ROOT="${SAAF_ORIGINAL_ROOT:-/root/autodl-tmp/tcl}"
MODE="${1:---checkpoint-only}"
if [[ "$MODE" != "--checkpoint-only" && "$MODE" != "--full-test" ]]; then
  echo "Usage: bash tools/verify_flair_on_server.sh [--checkpoint-only|--full-test]" >&2
  exit 2
fi
MANIFEST="$ORIGINAL_ROOT/output/tdbi_nochange_hardneg/tdbi_real3w_plus_nochange6k_manifest_v2_nochange_other.json"
CLASS_MAP="$ORIGINAL_ROOT/output/tdbi_dg_class_map_flair.json"
FULL="$ORIGINAL_ROOT/output/tdbi_pseudo_student/student_textname_spat_asymdice035065_real3w_plus_nochange6k_v1/best.pth"
PLAIN="$ORIGINAL_ROOT/output/tdbi_pseudo_student/student_matched_flair_dtcl_plain_v1/best.pth"
for file in "$MANIFEST" "$CLASS_MAP" "$FULL" "$PLAIN"; do
  if [[ ! -f "$file" ]]; then
    echo "Missing required file: $file" >&2
    exit 1
  fi
done
cd "$RELEASE_ROOT"
mkdir -p outputs/verification
RUN_DIR="$(mktemp -d "$RELEASE_ROOT/outputs/verification/flair.XXXXXXXX")"
python tools/verify_against_original.py --original-root "$ORIGINAL_ROOT" --checkpoint "$FULL" --manifest "$MANIFEST" --class-map "$CLASS_MAP" --variant conditioned --samples 8 --output "$RUN_DIR/full_checkpoint.json"
python tools/verify_against_original.py --original-root "$ORIGINAL_ROOT" --checkpoint "$PLAIN" --manifest "$MANIFEST" --class-map "$CLASS_MAP" --variant plain --samples 8 --output "$RUN_DIR/plain_checkpoint.json"
if [[ "$MODE" == "--full-test" ]]; then
  python -m saaf evaluate --manifest "$MANIFEST" --class-map "$CLASS_MAP" --checkpoint "$FULL" --variant conditioned --dataset Flair-RSGen --expected-count 8889 --out-root "$RUN_DIR/full_test"
  python -m saaf evaluate --manifest "$MANIFEST" --class-map "$CLASS_MAP" --checkpoint "$PLAIN" --variant plain --dataset Flair-RSGen --expected-count 8889 --out-root "$RUN_DIR/plain_test"
fi
echo "Validation complete. Reports: $RUN_DIR"
