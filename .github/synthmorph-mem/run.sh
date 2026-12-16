#!/usr/bin/env bash
# Measure mri_synthmorph memory usage with an official FreeSurfer fspython.
#
# Usage: run.sh <variant> <dist-dir-url> <file-regex> <outdir>
#   variant: label for the run (e.g. mac-arm64-native)
#   dist-dir-url: FreeSurfer distribution directory (e.g. .../freesurfer/8.1.0)
#   file-regex: regex selecting the package file name for this platform
#   outdir: where logs and results are written
set -uo pipefail

variant=$1
base=$2
pattern=$3
out=$(mkdir -p "$4" && cd "$4" && pwd)
work=${RUNNER_TEMP:-/tmp}/fswork
mkdir -p "$work"
os=$(uname -s)

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$out/steps.log"; }

# ---------------------------------------------------------------- host info
{
    echo "variant: $variant"
    echo "base: $base pattern: $pattern"
    echo "uname: $(uname -a)"
    if [ "$os" = Darwin ]; then
        sw_vers
        echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
        echo "hw.memsize: $(sysctl -n hw.memsize)"
        echo "hw.ncpu: $(sysctl -n hw.ncpu)"
        echo "hw.optional.arm64: $(sysctl -n hw.optional.arm64 2>/dev/null)"
        echo "rosetta installed: $(/usr/bin/pgrep -q oahd && echo yes || echo no)"
        echo "swap: $(sysctl -n vm.swapusage)"
        system_profiler SPDisplaysDataType 2>/dev/null
    else
        lscpu | head -20
        free -m
    fi
    df -h "$work"
} >"$out/host.txt" 2>&1
cat "$out/host.txt"

# ---------------------------------------------------------------- install
# Pick the package from the server index: prefer a tarball (partial extraction
# saves disk space), fall back to a .pkg on macOS.
curl -fsSL --retry 5 "$base/" -o "$out/index.html" || log "cannot fetch index $base/"
names=$(grep -oE 'href="[^"]+"' "$out/index.html" | sed 's/href="//; s/"$//' | grep -E "$pattern" | sort -u)
echo "$names" | tee -a "$out/steps.log"
file=$(echo "$names" | grep -E '\.tar\.gz$' | head -1)
[ -z "$file" ] && [ "$os" = Darwin ] && file=$(echo "$names" | grep -E '\.pkg$' | head -1)
[ -n "$file" ] || { log "no package matching '$pattern' in $base/"; exit 1; }
url=$base/$file
echo "url: $url" >>"$out/host.txt"
log "downloading $url"

members=('*/SetUpFreeSurfer.sh' '*/FreeSurferEnv.sh' '*/bin/fspython' '*/bin/mri_synthmorph'
         '*/python/*' '*/models/synthmorph*' '*/average/mni305.cor.mgz'
         '*/subjects/fsaverage/mri/T1.mgz' '*/build-stamp.txt')
if [[ $file == *.tar.gz ]]; then
    # GNU tar needs --wildcards; bsdtar (macOS) matches patterns by default.
    tarw=; [ "$os" = Darwin ] || tarw=--wildcards
    curl -fL --retry 5 --retry-delay 10 "$url" | tar -xzf - -C "$work" $tarw "${members[@]}" \
        || log "curl/tar exit code non-zero (missing members are tolerated)"
else
    pkg=$work/fs.pkg
    curl -fL --retry 5 --retry-delay 10 -o "$pkg" "$url" || { log "download failed"; exit 1; }
    ls -l "$pkg" | tee -a "$out/steps.log"
    log "expanding pkg"
    pkgutil --expand-full "$pkg" "$work/pkg" || { log "pkgutil failed"; exit 1; }
    rm -f "$pkg"
fi
setup=$(find "$work" -name SetUpFreeSurfer.sh -not -path '*/Scripts/*' | head -1)
[ -f "$setup" ] || { log "SetUpFreeSurfer.sh not found"; exit 1; }
export FREESURFER_HOME=$(dirname "$setup")
log "FREESURFER_HOME=$FREESURFER_HOME"
cat "$FREESURFER_HOME/build-stamp.txt" 2>/dev/null | tee -a "$out/host.txt"
ls -l "$FREESURFER_HOME/models/" | grep -i synthmorph | tee -a "$out/host.txt"
df -h "$work" | tee -a "$out/host.txt"

fspy=$FREESURFER_HOME/bin/fspython
pybin=$FREESURFER_HOME/python/bin/python3
file -L "$pybin" | tee -a "$out/host.txt"

# ---------------------------------------------------------------- env info
"$fspy" -m pip freeze >"$out/pip-freeze.txt" 2>&1
"$fspy" - >"$out/tf-info.txt" 2>&1 <<'EOF'
import os, platform, subprocess, sys
print('python', sys.version)
print('machine', platform.machine())
try:
    print('proc_translated', subprocess.run(['sysctl', '-n', 'sysctl.proc_translated'],
          capture_output=True, text=True).stdout.strip())
except Exception as e:
    print('proc_translated n/a', e)
print('TF_USE_LEGACY_KERAS', os.environ.get('TF_USE_LEGACY_KERAS'))
import numpy as np
print('numpy', np.__version__)
import tensorflow as tf
print('tensorflow', tf.__version__)
print('keras (tf.keras)', tf.keras.__version__ if hasattr(tf.keras, '__version__') else '?')
try:
    import keras; print('keras pkg', keras.__version__)
except Exception as e:
    print('keras pkg n/a', e)
print('physical devices', tf.config.list_physical_devices())
print('build info', dict(tf.sysconfig.get_build_info()))
try:
    import importlib.metadata as md
    print('tensorflow-metal', md.version('tensorflow-metal'))
except Exception as e:
    print('tensorflow-metal not installed')
EOF
cat "$out/tf-info.txt"

# ---------------------------------------------------------------- run
mov=$FREESURFER_HOME/subjects/fsaverage/mri/T1.mgz
fix=$FREESURFER_HOME/average/mni305.cor.mgz
cd "$work"

if [ "$os" = Darwin ]; then timecmd=(/usr/bin/time -l); else timecmd=(/usr/bin/time -v); fi

log "running mri_synthmorph joint"
start=$(date +%s)
"${timecmd[@]}" "$FREESURFER_HOME/bin/mri_synthmorph" register -m joint \
    -o "$work/out.mgz" "$mov" "$fix" >"$out/synthmorph.log" 2>"$out/time.txt" &
tpid=$!

# Sample memory of the python process (the wrapper scripts exec into it).
echo "t_s,pid,rss_kb,vsz_kb,footprint,swap" >"$out/samples.csv"
pypid=
while kill -0 "$tpid" 2>/dev/null; do
    [ -z "$pypid" ] && pypid=$(pgrep -P "$tpid" | head -1)
    if [ -n "$pypid" ] && kill -0 "$pypid" 2>/dev/null; then
        read -r rss vsz < <(ps -o rss=,vsz= -p "$pypid")
        if [ "$os" = Darwin ]; then
            fp=$(top -l 1 -pid "$pypid" -stats mem 2>/dev/null | tail -1 | tr -d ' ')
            swap=$(sysctl -n vm.swapusage | awk '{print $6}')
        else
            fp=NA
            swap=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print (t-f)"K"}' /proc/meminfo)
        fi
        echo "$(( $(date +%s) - start )),$pypid,$rss,$vsz,$fp,$swap" >>"$out/samples.csv"
    fi
    sleep 1
done
wait "$tpid"
rc=$?
dur=$(( $(date +%s) - start ))
log "exit code $rc after ${dur}s"
cat "$out/synthmorph.log"
cat "$out/time.txt"

# ---------------------------------------------------------------- summary
if [ "$os" = Darwin ]; then
    maxrss_b=$(awk '/maximum resident set size/{print $1}' "$out/time.txt")
    peakfp_b=$(awk '/peak memory footprint/{print $1}' "$out/time.txt")
    maxrss_mb=$(( ${maxrss_b:-0} / 1048576 ))
    peakfp_mb=$(( ${peakfp_b:-0} / 1048576 ))
else
    maxrss_kb=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "$out/time.txt")
    maxrss_mb=$(( ${maxrss_kb:-0} / 1024 ))
    peakfp_mb=NA
fi
samp_max_mb=$(awk -F, 'NR>1 && $3>m{m=$3}END{print int(m/1024)}' "$out/samples.csv")
tfver=$(awk '/^tensorflow /{print $2}' "$out/tf-info.txt")
mach=$(awk '/^machine /{print $2}' "$out/tf-info.txt")
devs=$(grep '^physical devices' "$out/tf-info.txt" | sed 's/^physical devices //; s/PhysicalDevice//g; s/,/;/g')

echo "variant,exit,seconds,maxrss_mb,peak_footprint_mb,sampled_max_rss_mb,py_machine,tensorflow,devices" >"$out/result.csv"
echo "$variant,$rc,$dur,$maxrss_mb,$peakfp_mb,$samp_max_mb,$mach,$tfver,\"$devs\"" >>"$out/result.csv"
cat "$out/result.csv"
exit 0
