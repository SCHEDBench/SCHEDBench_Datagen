#!/usr/bin/env bash
# Generate all five dataset variants (v1, v2, v3A, v3B, v4).
#
# Each variant flips a different combination of theming / paraphrasing / shuffle
# in config/translation_config.yaml, runs step1 (translate) and step3 (compile
# with --sample_random), and saves outputs as:
#
#   outputs/compiled/full_compiled_v1_plain_randomized.json
#   outputs/compiled/full_compiled_v2_plain_shuffled_randomized.json
#   outputs/compiled/full_compiled_v3A_themed_randomized.json
#   outputs/compiled/full_compiled_v3B_paraphrased_randomized.json
#   outputs/compiled/full_compiled_v4_templated_shuffled_randomized.json
#   outputs/raw-translations-{v1,v2,v3A,v3B,v4}/        (per-domain raw .json)
#
# Per-axis seeds in the YAML are left untouched (default 0), so:
#   v2 <-> v4 share the same constraint shuffle order
#   v3A <-> v4 share the same theme assignments
#   v3B <-> v4 share the same paraphrase template picks
#
# After all selected variants are built, step3b_subsample.py runs once over
# every variant produced this session, writing aligned subsamples with the
# suffix `_subsampled_all_and_some_100`. Skip with SKIP_SUBSAMPLE=1.
#
# Usage:
#   ./generate_all_variants.sh                          # full pipeline (all 5 + subsample)
#   VARIANTS="v1 v4" ./generate_all_variants.sh         # subset only (still subsampled)
#   SKIP_SUBSAMPLE=1 ./generate_all_variants.sh         # build variants, skip subsampling

set -euo pipefail

CONFIG="config/translation_config.yaml"
COMPILED_DIR="outputs/compiled"
RAW_DIR="outputs/raw-translations"

VARIANTS="${VARIANTS:-v1 v2 v3A v3B v4}"

# Restore the config flags on exit (success or failure) so an aborted run
# doesn't leave the YAML in a half-edited state.
ORIG_CONFIG="$(mktemp)"
cp "$CONFIG" "$ORIG_CONFIG"
trap 'cp "$ORIG_CONFIG" "$CONFIG"; rm -f "$ORIG_CONFIG" "${CONFIG}.bak"' EXIT

mkdir -p "$COMPILED_DIR"

set_flags() {
  local shuffle="$1"
  local theming="$2"
  local paraphrasing="$3"
  sed -i.bak -E \
    -e "s/^shuffle: .*/shuffle: ${shuffle}/" \
    -e "s/^theming: .*/theming: ${theming}/" \
    -e "s/^paraphrasing: .*/paraphrasing: ${paraphrasing}/" \
    "$CONFIG"
}

run_variant() {
  local name="$1"
  local shuffle="$2"
  local theming="$3"
  local paraphrasing="$4"
  local suffix="$5"
  local description="$6"
  local output_file="${COMPILED_DIR}/full_compiled_${name}_${suffix}.json"

  echo
  echo "=========================================================="
  echo "  ${name}: ${description}"
  echo "  (theming=${theming}, paraphrasing=${paraphrasing}, shuffle=${shuffle})"
  echo "  → ${output_file}"
  echo "=========================================================="

  rm -rf "$RAW_DIR"
  set_flags "$shuffle" "$theming" "$paraphrasing"

  python step1_translate.py
  python step3_compile.py --sample_random --output_file "$output_file"

  rm -rf "${RAW_DIR}-${name}"
  mv "$RAW_DIR" "${RAW_DIR}-${name}"
}

# Build a mapping of variant -> output filename so the final summary can print
# the exact files written.
declare -a WRITTEN_FILES=()

for variant in $VARIANTS; do
  case "$variant" in
    v1)
      run_variant "v1"  "false" "false" "false" "plain_randomized"                       "plain canonical (byte-equal to legacy plain prose)"
      WRITTEN_FILES+=("${COMPILED_DIR}/full_compiled_v1_plain_randomized.json")
      ;;
    v2)
      run_variant "v2"  "true"  "false" "false" "plain_shuffled_randomized"              "plain + constraint shuffle"
      WRITTEN_FILES+=("${COMPILED_DIR}/full_compiled_v2_plain_shuffled_randomized.json")
      ;;
    v3A)
      run_variant "v3A" "false" "true"  "false" "themed_randomized"                      "themed entities (no paraphrasing, no shuffle)"
      WRITTEN_FILES+=("${COMPILED_DIR}/full_compiled_v3A_themed_randomized.json")
      ;;
    v3B)
      run_variant "v3B" "false" "false" "true"  "paraphrased_randomized"                 "paraphrased wording (plain names, no shuffle)"
      WRITTEN_FILES+=("${COMPILED_DIR}/full_compiled_v3B_paraphrased_randomized.json")
      ;;
    v4)
      run_variant "v4"  "true"  "true"  "true"  "templated_shuffled_randomized"          "themed + paraphrased + shuffled"
      WRITTEN_FILES+=("${COMPILED_DIR}/full_compiled_v4_templated_shuffled_randomized.json")
      ;;
    *)
      echo "Unknown variant: ${variant} (expected one of: v1 v2 v3A v3B v4)" >&2
      exit 1
      ;;
  esac
done

echo
echo "=========================================================="
echo "  Full datasets written:"
for f in "${WRITTEN_FILES[@]}"; do
  printf "    %s\n" "$f"
done
echo "=========================================================="

# ────────────────────────────────────────────────────────────────────────────
# Subsample pass: align a smaller cross-variant slice via step3b_subsample.py.
# Selection is stable across runs (MD5 hash of source_instance), so the same
# problems are picked across every variant we just produced.
# ────────────────────────────────────────────────────────────────────────────
if [ "${SKIP_SUBSAMPLE:-0}" != "1" ]; then
  echo
  echo "=========================================================="
  echo "  Subsampling (all_and_some_100)"
  echo "=========================================================="

  SUBSAMPLE_SUFFIX="_subsampled_all_and_some_100"
  python step3b_subsample.py \
    "${WRITTEN_FILES[@]}" \
    --size 0.15 \
    --domain itc=all \
    --domain inrc=all \
    --domain nsplib=all \
    --domain jssp=100 \
    --domain rcpsp_mm=100 \
    --domain rcpsp_sm=100 \
    --out-suffix "$SUBSAMPLE_SUFFIX"

  echo
  echo "=========================================================="
  echo "  Subsampled outputs:"
  for f in "${WRITTEN_FILES[@]}"; do
    printf "    %s\n" "${f%.json}${SUBSAMPLE_SUFFIX}.json"
  done
  echo "=========================================================="
else
  echo
  echo "SKIP_SUBSAMPLE=1 — skipping subsample step."
fi
