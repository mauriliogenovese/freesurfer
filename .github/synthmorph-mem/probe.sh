#!/usr/bin/env bash
# Probe PyTorch Conv3d memory on this machine: the official fspython's torch and,
# if PROBE_NEW_TORCH=1, the latest torch from PyPI in a venv (plus a full
# mri_synthstrip run from this repo with that torch, on CPU and on MPS).
#
# Usage: probe.sh <fs-dir> <outdir>   (fs-dir prepared by run.sh)
set -uo pipefail
fsdir=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
os=$(uname -s)
export FREESURFER_HOME=$fsdir
work=${RUNNER_TEMP:-/tmp}/probework; mkdir -p "$work"
if [ "$os" = Darwin ]; then timecmd=(/usr/bin/time -l); else timecmd=(/usr/bin/time -v); fi
csv=$out/conv3d.csv
echo "label,torch,device,size,cin,cout,flags,status,seconds,base_rss_mb,peak_rss_mb,vol2col_mb,peak_footprint_mb" >"$csv"

footprint() {  # peak footprint (MB) from a time -l file, NA on Linux
    awk '/peak memory footprint/{printf "%.0f", $1/1048576; f=1} END{if(!f) printf "NA"}' "$1"
}

probe() {  # probe <label> <python> <args...>
    local label=$1 py=$2; shift 2
    local tag; tag=$(echo "$label $*" | tr ' ' '_')
    "${timecmd[@]}" "$py" "$here/conv3d_probe.py" "$@" >"$work/p.out" 2>"$out/$tag.time.txt"
    local line; line=$(grep '^RESULT,' "$work/p.out" | sed 's/^RESULT,//')
    [ -z "$line" ] && line="?,$1,$2,$3,$4,${5:-},killed/crashed: $(grep -m1 -iE 'error|signal|killed|no such|abnormal' "$out/$tag.time.txt" | tr ',' ';'),,,,"
    echo "$label,$line,$(footprint "$out/$tag.time.txt")" | tee -a "$csv"
}

cases() {  # cases <label> <python> <devices...>
    local label=$1 py=$2; shift 2
    "$py" "$here/conv3d_probe.py" info >"$out/$label.info.txt" 2>&1; cat "$out/$label.info.txt"
    for n in 128 160; do
        probe "$label" "$py" cpu $n 16 16
        probe "$label" "$py" cpu $n 16 16 channels_last
        probe "$label" "$py" cpu $n 16 16 nomkldnn
    done
    probe "$label" "$py" cpu 256 1 16
    for d in "$@"; do
        probe "$label" "$py" "$d" 128 16 16
        probe "$label" "$py" "$d" 160 16 16
    done
}

mps=(); [ "$os" = Darwin ] && [ "$(uname -m)" = arm64 ] && mps=(mps)
cases fspython "$fsdir/bin/fspython" ${mps[@]+"${mps[@]}"}

if [ "${PROBE_NEW_TORCH:-0}" = 1 ]; then
    py=$(command -v python3.12 || command -v python3)
    "$py" -m venv "$work/venv" && "$work/venv/bin/pip" install -q --upgrade pip
    "$work/venv/bin/pip" install -q torch numpy surfa 2>&1 | tail -5
    "$work/venv/bin/pip" freeze >"$out/newtorch-pip-freeze.txt"
    cases newtorch "$work/venv/bin/python" ${mps[@]+"${mps[@]}"}

    # Full mri_synthstrip from this repo with the new torch, CPU and (arm64) MPS.
    mov=$fsdir/subjects/fsaverage/mri/T1.mgz
    cat >"$work/torch_mps.py" <<'PY'
import sys
src = open(sys.argv[1]).read().replace("torch.device('cpu')", "torch.device('mps')")
sys.argv = sys.argv[1:]
exec(compile(src, sys.argv[0], 'exec'), {'__name__': '__main__', '__file__': sys.argv[0]})
PY
    for d in cpu ${mps[@]+"${mps[@]}"}; do
        launch=(); [ "$d" = mps ] && launch=("$work/torch_mps.py")
        start=$(date +%s)
        perl -e 'alarm shift; exec @ARGV' 3000 "${timecmd[@]}" "$work/venv/bin/python" ${launch[@]+"${launch[@]}"} "$repo/mri_synthstrip/mri_synthstrip" \
            -i "$mov" -o "$work/strip_$d.mgz" -m "$work/mask_$d.mgz" >"$out/synthstrip-newtorch-$d.log" 2>"$out/synthstrip-newtorch-$d.time.txt"
        rc=$?
        echo "synthstrip newtorch $d: exit $rc, $(( $(date +%s) - start )) s, footprint $(footprint "$out/synthstrip-newtorch-$d.time.txt") MB" | tee -a "$out/summary.txt"
        tail -3 "$out/synthstrip-newtorch-$d.time.txt"
    done
fi
cat "$csv"
exit 0
