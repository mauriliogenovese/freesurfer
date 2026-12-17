#!/usr/bin/env bash
# Verify the slab-wise conv3d of mri_synthstrip: same output as the original
# script, and the memory it needs when oneDNN is missing (macOS arm64).
#
# Usage: slab_test.sh <fs-dir> <outdir>   (fs-dir prepared by run.sh)
set -uo pipefail
fsdir=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
os=$(uname -s)
export FREESURFER_HOME=$fsdir
py=$fsdir/bin/fspython
work=${RUNNER_TEMP:-/tmp}/slabwork; mkdir -p "$work"
if [ "$os" = Darwin ]; then timecmd=(/usr/bin/time -l); else timecmd=(/usr/bin/time -v); fi
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$out/summary.txt"; }

# Original script (before the change) and patched script (this checkout).
orig_sha=39b0a2e794800bc4ab592869279de2d6f4b424fc
git -C "$repo" fetch -q --depth 1 origin "$orig_sha" && \
    git -C "$repo" show "$orig_sha:mri_synthstrip/mri_synthstrip" >"$work/orig.py" || { log "cannot get original script"; exit 1; }
cp "$repo/mri_synthstrip/mri_synthstrip" "$work/patched.py"
grep -q conv3d_slabs "$work/orig.py" && { log "original already has conv3d_slabs?"; exit 1; }
cat >"$work/nomkldnn.py" <<'PY'
import runpy, sys
import torch
torch.backends.mkldnn.enabled = False
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
PY

"$py" -c 'import torch; print("torch", torch.__version__, "mkldnn available", torch.backends.mkldnn.is_available())' | tee -a "$out/summary.txt"

log "layer test"
"$py" "$here/slab_layer_test.py" "$work/patched.py" >"$out/layer_test.csv" 2>&1
grep RESULT "$out/layer_test.csv" | tee -a "$out/summary.txt"

# Inputs: fsaverage T1 (conformed shape 256^3) and a version with everything
# outside a centered 170^3 box zeroed (conformed shape 192^3, the minimum).
full=$fsdir/subjects/fsaverage/mri/T1.mgz
small=$work/T1_box170.mgz
"$py" - "$full" "$small" <<'PY'
import sys, numpy as np, surfa as sf
img = sf.load_volume(sys.argv[1])
keep = np.zeros(img.shape[:3], bool)
c = [s // 2 for s in img.shape[:3]]
keep[tuple(slice(i - 85, i + 85) for i in c)] = True
img.data[~keep] = 0
img.save(sys.argv[2])
PY

echo "case,exit,seconds,peak_footprint_mb,maxrss_mb" >"$out/runs.csv"
run() {  # run <case> <timeout-s> <input> <python args...>
    local c=$1 to=$2 in=$3; shift 3
    log "run $c"
    local start; start=$(date +%s)
    perl -e 'alarm shift; exec @ARGV' "$to" "${timecmd[@]}" "$py" "$@" -i "$in" \
        -o "$work/$c.strip.mgz" -m "$out/$c.mask.mgz" -d "$work/$c.sdt.mgz" >"$out/$c.log" 2>"$out/$c.time.txt"
    local rc=$? dur=$(( $(date +%s) - start )) fp rss
    fp=$(awk '/peak memory footprint/{printf "%.0f", $1/1048576}' "$out/$c.time.txt")
    if [ "$os" = Darwin ]; then rss=$(awk '/maximum resident set size/{printf "%.0f", $1/1048576}' "$out/$c.time.txt")
    else rss=$(awk -F: '/Maximum resident set size/{printf "%.0f", $2/1024}' "$out/$c.time.txt"); fi
    echo "$c,$rc,$dur,${fp:-NA},${rss:-NA}" | tee -a "$out/runs.csv" "$out/summary.txt"
}
cmp() {  # cmp <case-a> <case-b>
    for k in sdt mask strip; do
        local d=$work; [ $k = mask ] && d=$out
        [ -f "$d/$1.$k.mgz" ] && [ -f "$d/$2.$k.mgz" ] || { log "COMPARE $1 vs $2 $k: missing output"; continue; }
        "$py" "$here/slab_compare.py" "$1 vs $2 $k" "$d/$1.$k.mgz" "$d/$2.$k.mgz" 2>&1 | tail -1 | tee -a "$out/summary.txt"
    done
}

if [ "$os" = Linux ]; then
    # Whole model without oneDNN, original vs slabs, single thread (deterministic
    # reductions: expected bitwise identical). The original needs ~25 GB at 192^3.
    run small_orig_nomkldnn_t1 3000 "$small" "$work/nomkldnn.py" "$work/orig.py" -t 1
    run small_patched_nomkldnn_t1 1800 "$small" "$work/nomkldnn.py" "$work/patched.py" -t 1
    cmp small_orig_nomkldnn_t1 small_patched_nomkldnn_t1
    # 256^3: shipping x86 path (oneDNN; patched = original code path) vs slab path.
    run full_orig 1200 "$full" "$work/orig.py"
    run full_patched 1200 "$full" "$work/patched.py"
    run full_patched_nomkldnn 2400 "$full" "$work/nomkldnn.py" "$work/patched.py"
    cmp full_orig full_patched
    cmp full_orig full_patched_nomkldnn
else
    # macOS arm64 (no oneDNN): patched uses slabs.
    run full_patched 2400 "$full" "$work/patched.py"
    run small_patched 1800 "$small" "$work/patched.py"
    run small_patched_t1 1800 "$small" "$work/patched.py" -t 1
    run small_orig_t1 2700 "$small" "$work/orig.py" -t 1
    cmp small_orig_t1 small_patched_t1
fi
cat "$out/runs.csv"
exit 0
