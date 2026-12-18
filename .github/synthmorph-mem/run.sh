#!/usr/bin/env bash
# Measure mri_synthmorph / mri_synthseg / mri_synthstrip memory usage with an official FreeSurfer fspython.
#
# Usage: run.sh <variant> <dist-dir-url> <file-regex> <fs-dir> <outdir> [models]
#   variant: label for the run (e.g. mac-arm64-native)
#   dist-dir-url: FreeSurfer distribution directory (e.g. .../freesurfer/8.1.0)
#   file-regex: regex selecting the package file name for this platform
#   fs-dir: where the trimmed FreeSurfer tree lives (reused if present, e.g.
#           restored from the Actions cache)
#   outdir: where logs and results are written
#   models: space-separated cases to run. For synthmorph (default tool) these
#           are models (default: rigid affine joint); for SM_TOOL=synthseg they
#           are option sets: default, cpu, parc_robust, parc_robust_cpu; for
#           SM_TOOL=synthstrip: default, nocsf, threads1.
#
# Environment: SM_TOOL=synthmorph|synthseg|synthstrip selects the tool (default synthmorph).
# SM_TORCH_MPS=1 (synthstrip, PyTorch) runs the installed script with its CPU
# device replaced by Apple's Metal (MPS) device, without touching FreeSurfer files.
# SM_HIDE_GPU=1 hides GPUs (e.g. Metal) from TensorFlow before
# mri_synthmorph runs, without touching the installed FreeSurfer files.
# SM_THREADS=N passes -j N and sets the usual thread-count variables of
# TensorFlow, OpenMP and the BLAS libraries (incl. Apple vecLib/Accelerate).
set -uo pipefail

variant=$1
base=$2
pattern=$3
fsdir=$4
out=$(mkdir -p "$5" && cd "$5" && pwd)
[ -z "${TF_MKL_ALLOC_MAX_BYTES:-}" ] && unset TF_MKL_ALLOC_MAX_BYTES
tool=${SM_TOOL:-synthmorph}
case $tool in
    synthseg) models=${6:-default parc_robust} ;;
    synthstrip) models=${6:-default nocsf threads1} ;;
    *) models=${6:-rigid affine joint} ;;
esac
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
        echo "rosetta (oahd running): $(/usr/bin/pgrep -q oahd && echo yes || echo no)"
        echo "ROSETTA_ADVERTISE_AVX=${ROSETTA_ADVERTISE_AVX:-}"
        echo "avx native: $(sysctl -n hw.optional.avx1_0 2>/dev/null) avx2: $(sysctl -n hw.optional.avx2_0 2>/dev/null)"
        echo "avx x86_64: $(arch -x86_64 /usr/sbin/sysctl -n hw.optional.avx1_0 2>&1) avx2: $(arch -x86_64 /usr/sbin/sysctl -n hw.optional.avx2_0 2>&1)"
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
# Files synthmorph needs, relative to FREESURFER_HOME.
subset=(SetUpFreeSurfer.sh FreeSurferEnv.sh build-stamp.txt FreeSurferColorLUT.txt
        bin/fspython bin/mri_synthmorph bin/mri_synthseg bin/mri_synthstrip
        python average/mni305.cor.mgz subjects/fsaverage/mri/T1.mgz)

if [ -f "$fsdir/bin/fspython" ]; then
    log "using cached FreeSurfer tree $fsdir"
else
    # Pick the package from the server index: prefer a tarball (partial
    # extraction saves disk space), fall back to a .pkg on macOS.
    curl -fsSL --retry 5 "$base/" -o "$work/index.html" || log "cannot fetch index $base/"
    names=$(grep -oE 'href="[^"]+"' "$work/index.html" | sed 's/href="//; s/"$//' | grep -E "$pattern" | sort -u)
    echo "$names" | tee -a "$out/steps.log"
    file=$(echo "$names" | grep -E '\.tar\.gz$' | head -1)
    [ -z "$file" ] && [ "$os" = Darwin ] && file=$(echo "$names" | grep -E '\.pkg$' | head -1)
    [ -z "$file" ] && [ "$os" = Linux ] && file=$(echo "$names" | grep -E '\.deb$' | head -1)
    [ -n "$file" ] || { log "no package matching '$pattern' in $base/"; exit 1; }
    url=$base/$file
    log "downloading $url"

    if [[ $file == *.deb ]]; then
        members=('*/SetUpFreeSurfer.sh' '*/FreeSurferEnv.sh' '*/FreeSurferColorLUT.txt'
                 '*/bin/fspython' '*/bin/mri_synthmorph' '*/bin/mri_synthseg' '*/bin/mri_synthstrip'
                 '*/python/*' '*/models/synthmorph*' '*/models/synthseg*' '*/models/synthstrip*' '*/average/mni305.cor.mgz'
                 '*/subjects/fsaverage/mri/T1.mgz' '*/build-stamp.txt')
        curl -fL --retry 5 --retry-delay 10 -o "$work/fs.deb" "$url" || { log "download failed"; exit 1; }
        dpkg-deb --fsys-tarfile "$work/fs.deb" | tar -xf - -C "$work" --wildcards "${members[@]}" \
            || log "tar exit code non-zero (missing members are tolerated)"
        rm -f "$work/fs.deb"
    elif [[ $file == *.tar.gz ]]; then
        members=('*/SetUpFreeSurfer.sh' '*/FreeSurferEnv.sh' '*/FreeSurferColorLUT.txt'
                 '*/bin/fspython' '*/bin/mri_synthmorph' '*/bin/mri_synthseg' '*/bin/mri_synthstrip'
                 '*/python/*' '*/models/synthmorph*' '*/models/synthseg*' '*/models/synthstrip*' '*/average/mni305.cor.mgz'
                 '*/subjects/fsaverage/mri/T1.mgz' '*/build-stamp.txt')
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
    src=$(dirname "$setup")
    log "installed tree $src, copying subset to $fsdir"

    mkdir -p "$fsdir"
    for f in "${subset[@]}"; do
        [ -e "$src/$f" ] || { log "missing $f"; continue; }
        mkdir -p "$fsdir/$(dirname "$f")"
        cp -RP "$src/$f" "$fsdir/$f"
    done
    mkdir -p "$fsdir/models"
    cp -RP "$src"/models/synthmorph* "$src"/models/synthseg* "$src"/models/synthstrip* "$fsdir/models/"
    rm -rf "$work/pkg" "$work/freesurfer" "$work/usr"
    log "subset ready"
fi

export FREESURFER_HOME=$fsdir
{
    echo "FREESURFER_HOME=$FREESURFER_HOME"
    cat "$FREESURFER_HOME/build-stamp.txt" 2>/dev/null
    ls -lL "$FREESURFER_HOME/models/"
    du -sh "$FREESURFER_HOME" "$FREESURFER_HOME/python" "$FREESURFER_HOME/models"
    file -L "$FREESURFER_HOME/python/bin/python3"
    df -h "$work"
} 2>&1 | tee -a "$out/host.txt"

fspy=$FREESURFER_HOME/bin/fspython

# ---------------------------------------------------------------- env info
"$fspy" -m pip freeze >"$out/pip-freeze.txt" 2>&1
"$fspy" - >"$out/tf-info.txt" 2>&1 <<'EOF'
import os, platform, subprocess, sys
print('python', sys.version.replace('\n', ' '))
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
try:
    import keras; print('keras', keras.__version__)
except Exception as e:
    print('keras n/a', e)
print('physical devices', tf.config.list_physical_devices())
try:
    import importlib.metadata as md
    print('tensorflow-metal', md.version('tensorflow-metal'))
except Exception:
    print('tensorflow-metal not installed')
print('build info', dict(tf.sysconfig.get_build_info()))
try:
    import torch
    print('torch', torch.__version__)
    print('torch threads', torch.get_num_threads())
    print('torch cuda', torch.cuda.is_available())
    print('torch mkldnn available', torch.backends.mkldnn.is_available())
    mps = getattr(torch.backends, 'mps', None)
    print('torch mps built', mps.is_built() if mps else 'n/a', 'available', mps.is_available() if mps else 'n/a')
except Exception as e:
    print('torch n/a', e)
EOF
cat "$out/tf-info.txt"

tfver=$(awk '/^tensorflow /{print $2}' "$out/tf-info.txt")
mach=$(awk '/^machine /{print $2}' "$out/tf-info.txt")
devs=$(grep '^physical devices' "$out/tf-info.txt" | sed 's/^physical devices //; s/PhysicalDevice//g; s/,/;/g')
if [ "$tool" = synthstrip ]; then
    tfver="torch $(awk '/^torch [0-9]/{print $2}' "$out/tf-info.txt")"
    devs=$(grep '^torch mps' "$out/tf-info.txt" | tr ',' ';')
fi

# ---------------------------------------------------------------- runs
mov=$FREESURFER_HOME/subjects/fsaverage/mri/T1.mgz
fix=$FREESURFER_HOME/average/mni305.cor.mgz
if [ "$os" = Darwin ]; then timecmd=(/usr/bin/time -l); else timecmd=(/usr/bin/time -v); fi
echo "variant,case,exit,seconds,maxrss_mb,peak_footprint_mb,sampled_max_rss_mb,cpu_pct_mean,cpu_pct_max,threads_max,py_machine,tensorflow,devices" >"$out/result.csv"
cd "$work"

# Command that runs mri_synthmorph: the installed wrapper, or a launcher that
# hides the GPUs first and then runs the same installed script.
cmd=("$FREESURFER_HOME/bin/mri_$tool")
if [ "${SM_HIDE_GPU:-0}" = 1 ]; then
    cat >"$work/hide_gpu.py" <<'PY'
import sys, runpy
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
print('SM_HIDE_GPU: visible devices', tf.config.get_visible_devices(), file=sys.stderr)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
PY
    cmd=("$FREESURFER_HOME/bin/fspython" "$work/hide_gpu.py" "$FREESURFER_HOME/python/scripts/mri_$tool")
    devs="GPU hidden: $devs"
fi
if [ "${SM_TORCH_MPS:-0}" = 1 ]; then
    # Run the installed synthstrip code with device 'cpu' replaced by 'mps'.
    cat >"$work/torch_mps.py" <<'PY'
import sys, importlib.util
script = sys.argv[1]
try:
    src = open(script).read()
except OSError:
    src = ''
if "torch.device('cpu')" not in src:
    # Installed wrapper: the code lives in fspylegacy.synthstrip.
    script = importlib.util.find_spec('fspylegacy.synthstrip').origin
    src = open(script).read()
assert "torch.device('cpu')" in src, script
src = src.replace("torch.device('cpu')", "torch.device('mps')").replace("device_name = 'CPU'", "device_name = 'MPS'")
print('SM_TORCH_MPS: running', script, 'on mps', file=sys.stderr)
sys.argv = sys.argv[1:]
g = {'__name__': '__main__', '__file__': script}
exec(compile(src, script, 'exec'), g)
PY
    cmd=("$FREESURFER_HOME/bin/fspython" "$work/torch_mps.py" "$FREESURFER_HOME/python/scripts/mri_$tool")
    devs="torch on MPS: $devs"
fi
jopt=()
if [ -n "${SM_THREADS:-}" ]; then
    export OMP_NUM_THREADS=$SM_THREADS TF_NUM_INTRAOP_THREADS=$SM_THREADS \
        TF_NUM_INTEROP_THREADS=$SM_THREADS VECLIB_MAXIMUM_THREADS=$SM_THREADS \
        OPENBLAS_NUM_THREADS=$SM_THREADS MKL_NUM_THREADS=$SM_THREADS \
        NUMEXPR_NUM_THREADS=$SM_THREADS
    case $tool in
        synthseg) jopt=(--threads "$SM_THREADS") ;;
        synthstrip) jopt=(-t "$SM_THREADS") ;;
        *) jopt=(-j "$SM_THREADS") ;;
    esac
    devs="threads=$SM_THREADS; $devs"
fi
log "tool: $tool command: ${cmd[*]} ${jopt[*]:-}"
env | grep -E 'THREADS|SM_|TF_MKL' | sort | tee -a "$out/steps.log"

run_model() {
    local m=$1 p="$out/$1"
    local args
    if [ "$tool" = synthseg ]; then
        case $m in
            default) args=() ;;
            cpu) args=(--cpu) ;;
            parc_robust) args=(--parc --robust) ;;
            parc_robust_cpu) args=(--parc --robust --cpu) ;;
            *) log "unknown synthseg case $m"; return ;;
        esac
        args=(--i "$mov" --o "$work/seg_$m.mgz" ${args[@]+"${args[@]}"})
    elif [ "$tool" = synthstrip ]; then
        case $m in
            default) args=() ;;
            nocsf) args=(--no-csf) ;;
            threads1) args=(-t 1) ;;
            *) log "unknown synthstrip case $m"; return ;;
        esac
        args=(-i "$mov" -o "$work/strip_$m.mgz" -m "$work/mask_$m.mgz" ${args[@]+"${args[@]}"})
    else
        args=(register -m "$m" -o "$work/out_$m.mgz" "$mov" "$fix")
    fi
    log "running mri_$tool case $m: ${args[*]} ${jopt[*]:-}"
    local start; start=$(date +%s)
    "${timecmd[@]}" "${cmd[@]}" "${args[@]}" ${jopt[@]+"${jopt[@]}"} >"$p.log" 2>"$p.time.txt" &
    local tpid=$! pypid= rss vsz cpu fp swap nth ticks prev= prevt=

    # Sample memory of the python process (the wrapper scripts exec into it).
    echo "t_s,pid,rss_kb,vsz_kb,cpu_pct,threads,footprint,swap_used" >"$p.samples.csv"
    while kill -0 "$tpid" 2>/dev/null; do
        [ -z "$pypid" ] && pypid=$(pgrep -P "$tpid" | head -1)
        if [ -n "$pypid" ] && kill -0 "$pypid" 2>/dev/null; then
            read -r rss vsz cpu < <(ps -o rss=,vsz=,%cpu= -p "$pypid")
            if [ "$os" = Darwin ]; then
                nth=$(( $(ps -M -p "$pypid" 2>/dev/null | wc -l) - 1 ))
                fp=$(top -l 1 -pid "$pypid" -stats mem 2>/dev/null | tail -1 | tr -d ' ')
                swap=$(sysctl -n vm.swapusage | awk '{print $6}')
            else
                # Linux ps %cpu is a lifetime average: use the utime+stime delta.
                ticks=$(awk '{print $14+$15}' /proc/$pypid/stat 2>/dev/null)
                now=$(date +%s.%N)
                if [ -n "$prev" ] && [ -n "$ticks" ]; then
                    cpu=$(awk -v a="$ticks" -v b="$prev" -v t="$now" -v u="$prevt" -v hz="$(getconf CLK_TCK)" \
                        'BEGIN{printf "%.0f", (a-b)/hz/(t-u)*100}')
                fi
                prev=$ticks prevt=$now
                nth=$(awk '/^Threads:/{print $2}' /proc/$pypid/status 2>/dev/null)
                fp=NA
                swap=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print (t-f)"K"}' /proc/meminfo)
            fi
            echo "$(( $(date +%s) - start )),$pypid,${rss:-0},${vsz:-0},${cpu:-0},${nth:-0},$fp,$swap" >>"$p.samples.csv"
        fi
        sleep 1
    done
    wait "$tpid"
    local rc=$? dur=$(( $(date +%s) - start ))
    log "case $m: exit code $rc after ${dur}s"
    tail -3 "$p.log"
    cat "$p.time.txt"

    local maxrss_mb peakfp_mb b kb
    if [ "$os" = Darwin ]; then
        b=$(awk '/maximum resident set size/{print $1}' "$p.time.txt")
        maxrss_mb=$(( ${b:-0} / 1048576 ))
        b=$(awk '/peak memory footprint/{print $1}' "$p.time.txt")
        peakfp_mb=$(( ${b:-0} / 1048576 ))
    else
        kb=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "$p.time.txt")
        maxrss_mb=$(( ${kb:-0} / 1024 ))
        peakfp_mb=NA
    fi
    local samp cpust; samp=$(awk -F, 'NR>1 && $3>m{m=$3}END{print int(m/1024)}' "$p.samples.csv")
    cpust=$(awk -F, 'NR>1 && $3>0{s+=$5; n++; if($5>c)c=$5; if($6>t)t=$6}END{printf "%.0f,%.0f,%d", (n?s/n:0), c, t}' "$p.samples.csv")
    echo "$variant,$m,$rc,$dur,$maxrss_mb,$peakfp_mb,$samp,$cpust,$mach,$tfver,\"$devs\"" >>"$out/result.csv"
}

[ "$models" = none ] && models=  # only prepare the tree (e.g. for probe.sh)
for m in $models; do
    run_model "$m"
done
cat "$out/result.csv"
exit 0
