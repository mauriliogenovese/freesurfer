#!/usr/bin/env bash
# onednn_equivalence.sh - show that fspylegacy.cpu_conv3d gives the same results.
#
# PyTorch builds without oneDNN (mkldnn), such as the macOS arm64 wheels, compute CPU 3D
# convolutions with slow_conv3d, which unfolds the whole input into a buffer of tens of
# GB. fspylegacy/cpu_conv3d.py computes them in depth slabs instead, and is a no-op when
# oneDNN is available. On Linux the slab path can be forced by disabling oneDNN
# (torch.backends.mkldnn.enabled = False), which is what this script does.
#
# Each PyTorch tool runs twice on the full volumes shipped with FreeSurfer (no crop):
#   onednn    : normal run, oneDNN convolutions (fix inactive)
#   no-onednn : oneDNN disabled, convolutions through fspylegacy.cpu_conv3d (the
#               code path of macOS arm64)
# and the outputs of the two runs are compared file by file. The final table reports
# wall time and peak RAM of both runs and the result of the comparison.
#
# Usage:
#   export FREESURFER_HOME=/usr/local/freesurfer/8.x
#   bash onednn_equivalence.sh [-r CHECKOUT] [-o OUTDIR] [-t THREADS] [-m MAXMEM_GB] [TOOL ...]
#
#   TOOL       any of: synthstrip pglands estimate_wm topofit wmh recon_any super_synth
#              (default: all of them)
#   -r DIR     git checkout of the branch with the fix, to patch an install without it
#              (default: the checkout this script is in, if any)
#   -o OUTDIR  work and output directory (default ./onednn-equivalence)
#   -t THREADS threads per tool (default: all cores)
#   -m GB      kill a run whose RAM goes above GB (default: 90% of the physical RAM)
#
# The fix is fspylegacy/cpu_conv3d.py plus a limit_cpu_conv3d_memory() call in each tool.
# A FreeSurfer built from the branch with the fix is used as it is. For an install
# without it (e.g. the official 8.2.0), pass -r with a git checkout of that branch: the
# script then builds a patched copy of python/scripts and python/packages in OUTDIR (the
# install itself is not modified). It takes cpu_conv3d.py from the checkout and applies
# the branch's changes to the seven tools (git diff from the commit that added
# cpu_conv3d.py to HEAD), matching the context with indentation ignored and
# re-indenting the added lines to fit the install's version of each file.
#
# Missing models (WMH-SynthSeg, recon-any, SuperSynth are not in the 8.2.0 packages)
# are downloaded from ftp.nmr.mgh.harvard.edu into OUTDIR/models.
#
# RAM (measured on a full volume, RSS + swap): WMH-SynthSeg and recon-any need about
# 40 GB with oneDNN and 32 GB without, SuperSynth about 21 GB and 18 GB (network
# activations); without the fix the no-onednn runs need far more (SuperSynth asks for
# ~120 GB). The other tools fit in 8 GB.
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-0}"; }

out=./onednn-equivalence threads= maxmem_gb= repo=
while getopts "r:o:t:m:h" opt; do
    case $opt in
        r) repo=$OPTARG ;;
        o) out=$OPTARG ;;
        t) threads=$OPTARG ;;
        m) maxmem_gb=$OPTARG ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
shift $((OPTIND - 1))
all_tools="synthstrip pglands estimate_wm topofit wmh recon_any super_synth"
tools=${*:-$all_tools}
for t in $tools; do
    [[ " $all_tools " == *" $t "* ]] || { echo "unknown tool: $t (choose from: $all_tools)" >&2; exit 1; }
done

[ "$(uname -s)" = Linux ] || { echo "Linux only (oneDNN has to be available to compare)" >&2; exit 1; }
fs=${FREESURFER_HOME:?set FREESURFER_HOME}
fs=$(cd "$fs" && pwd -P)
mkdir -p "$out" && out=$(cd "$out" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
threads=${threads:-$(nproc)}
mem_total_mb=$(awk '/^MemTotal:/{print int($2/1024)}' /proc/meminfo)
maxmem_mb=$(( ${maxmem_gb:-0} * 1024 )); [ "$maxmem_mb" -gt 0 ] || maxmem_mb=$(( mem_total_mb * 9 / 10 ))
export FS_FREESURFERENV_NO_OUTPUT=1

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$out/steps.log"; }
die() { log "ERROR: $*"; exit 1; }
: >"$out/steps.log"
log "FREESURFER_HOME=$fs ($(cat "$fs/build-stamp.txt" 2>/dev/null)); out=$out; threads=$threads; RAM limit $((maxmem_mb / 1024)) GB"

# ------------------------------------------------------------------ the fix
# H = FREESURFER_HOME used for the runs: the install, or a patched shadow of it
H=$fs
has_fix() {  # has_fix <tree>
    find "$1/python/packages" -maxdepth 2 -path '*fspylegacy/cpu_conv3d.py' 2>/dev/null | grep -q . &&
        grep -Rlq --include='*.py' --include='mri_*' --include='mris_*' --include=dsurffe \
            limit_cpu_conv3d_memory "$1/python/scripts" "$1/python/packages" 2>/dev/null
}
# tools changed by the fix: <path in the git checkout>:<path in the install>
fix_files="mri_synthstrip/mri_synthstrip:python/scripts/mri_synthstrip
mri_pglands_seg/mri_pglands_seg:python/scripts/mri_pglands_seg
mris_estimate_wm/mris_estimate_wm:python/scripts/mris_estimate_wm
scripts/dsurffe:python/scripts/dsurffe
mri_WMHsynthseg/WMHSynthSeg/inference.py:python/packages/WMHSynthSeg/inference.py
recon_any/recon-any/inference.py:python/packages/recon-any/inference.py
mri_super_synth/SuperSynth/scripts/inference.py:python/packages/SuperSynth/scripts/inference.py"
if ! has_fix "$fs"; then
    if [ -z "$repo" ] && git -C "$here" rev-parse --show-toplevel >/dev/null 2>&1; then
        repo=$(git -C "$here" rev-parse --show-toplevel)
    fi
    [ -n "$repo" ] && git -C "$repo" cat-file -e HEAD:python/fspylegacy/cpu_conv3d.py 2>/dev/null ||
        die "the install has no fspylegacy/cpu_conv3d.py: pass -r with a git checkout of the branch with the fix"
    repo=$(cd "$repo" && git rev-parse --show-toplevel)
    base=$(git -C "$repo" log --diff-filter=A --format=%H HEAD -- python/fspylegacy/cpu_conv3d.py | tail -1)
    git -C "$repo" rev-parse -q --verify "$base^" >/dev/null ||
        die "cannot find the commit before the fix in $repo (shallow clone? run git fetch --unshallow)"
    H=$out/shadow/freesurfer
    log "fix not in the install: building a patched shadow tree in $H from $repo ($(git -C "$repo" rev-parse --abbrev-ref HEAD) $(git -C "$repo" rev-parse --short HEAD), changes since ${base:0:10}^)"
    rm -rf "$out/shadow"; mkdir -p "$H/python" "$out/shadow/diffs"
    for e in "$fs"/* "$fs"/.[!.]*; do
        [ -e "$e" ] || continue
        [ "$(basename "$e")" = python ] || ln -s "$e" "$H/"
    done
    for e in "$fs"/python/*; do
        case $(basename "$e") in
            scripts|packages) cp -RL "$e" "$H/python/" ;;
            *) ln -s "$e" "$H/python/" ;;
        esac
    done
    mkdir -p "$H/python/packages/fspylegacy"
    [ -f "$H/python/packages/fspylegacy/__init__.py" ] || : >"$H/python/packages/fspylegacy/__init__.py"
    git -C "$repo" show HEAD:python/fspylegacy/cpu_conv3d.py >"$H/python/packages/fspylegacy/cpu_conv3d.py"
    # apply_diff.py <diff> <file>: applies a diff that only adds lines, finding each hunk's
    # context with whitespace ignored and re-indenting the added lines like the nearest
    # context line of the target (the 8.2.0 scripts are not indented like the branch's)
    cat >"$out/shadow/apply_diff.py" <<'PY'
import re, sys
diff, path = sys.argv[1:3]
hunks, body = [], False
for line in open(diff).read().splitlines():
    if line.startswith('@@'):
        hunks.append([int(re.match(r'@@ -(\d+)', line).group(1)), []]); body = True
    elif line.startswith('diff --git'):
        body = False
    elif body and line[:1] in (' ', '+', '-'):
        hunks[-1][1].append(line)
    elif body and line == '':
        hunks[-1][1].append(' ')
target = open(path).read().splitlines()
ind = lambda s: len(s) - len(s.lstrip(' '))
for start, lines in reversed(hunks):
    if any(l[0] == '-' for l in lines):
        sys.exit(f'{path}: the diff removes lines, cannot re-indent it')
    old = [l[1:].strip() for l in lines if l[0] == ' ']
    found = [i for i in range(len(target) - len(old) + 1)
             if [t.strip() for t in target[i:i + len(old)]] == old]
    if not found:
        sys.exit(f'{path}: context of the hunk at line {start} not found')
    pos = min(found, key=lambda i: abs(i + 1 - start))
    new, k, delta = [], 0, None
    for j, l in enumerate(lines):
        if l[0] == ' ':
            new.append(target[pos + k]); k += 1; continue
        if delta is None:  # nearest non-blank context line: before the added block, else after
            ctx = [(target[pos + i], c[1:]) for i, c in enumerate(x for x in lines if x[0] == ' ')]
            before = [c for c in ctx[:k] if c[1].strip()]
            after = [c for c in ctx[k:] if c[1].strip()]
            t, d = (before[-1] if before else after[0])
            delta = ind(t) - ind(d)
        s = l[1:]
        if s.strip():
            if delta < 0 and ind(s) < -delta:
                sys.exit(f'{path}: cannot re-indent {s!r}')
            s = ' ' * delta + s if delta >= 0 else s[-delta:]
        new.append(s)
    target[pos:pos + len(old)] = new
open(path, 'w').write('\n'.join(target) + '\n')
PY
    while IFS=: read -r src dst; do
        d=$out/shadow/diffs/$(basename "$(dirname "$src")")_$(basename "$src").diff
        git -C "$repo" diff "$base^" HEAD -- "$src" >"$d"
        [ -s "$d" ] || die "$src: no changes in $repo since ${base:0:10}^"
        FREESURFER_HOME=$fs "$fs/bin/fspython" -I "$out/shadow/apply_diff.py" "$d" "$H/$dst" >>"$out/steps.log" 2>&1 ||
            die "the changes to $src do not apply to $dst (see steps.log)"
    done <<<"$fix_files"
    has_fix "$H" || die "patched tree still has no fix"
fi
py=$H/bin/fspython
FREESURFER_HOME=$H "$py" -c 'import torch, sys; sys.exit(0 if torch.backends.mkldnn.is_available() else 1)' ||
    die "this PyTorch has no oneDNN: nothing to compare against"
log "torch $(FREESURFER_HOME=$H "$py" -c 'import torch; print(torch.__version__)' 2>/dev/null), oneDNN available"

# sitecustomize loaded through FS_LOCAL_PYTHONPATH (prepended to PYTHONPATH by fspython):
# disables oneDNN when ONEDNN_EQ_DISABLE=1, and at exit records whether the slab wrapper
# was installed, so each run proves which convolution path it took.
mkdir -p "$out/site"
cat >"$out/site/sitecustomize.py" <<'PY'
import atexit, os, sys
if os.environ.get('ONEDNN_EQ_DISABLE') == '1':
    try:
        import torch
        torch.backends.mkldnn.enabled = False
    except ImportError:
        pass

def _onednn_eq_report():
    probe = os.environ.get('ONEDNN_EQ_PROBE')
    if not probe or 'torch' not in sys.modules:
        return
    torch = sys.modules['torch']
    m = sys.modules.get('fspylegacy.cpu_conv3d')
    wrapper = m is not None and getattr(m, '_original_conv3d', None) is not None
    with open(probe, 'a') as f:
        f.write(f'{os.path.basename(sys.argv[0] or "python")} '
                f'mkldnn_enabled={torch.backends.mkldnn.enabled} '
                f'cpu_conv3d_imported={m is not None} slab_wrapper={wrapper}\n')

atexit.register(_onednn_eq_report)
PY

# ------------------------------------------------------------------ inputs and models
S1=$fs/subjects/sample-001.mgz
FSA=$fs/subjects/fsaverage
[ -f "$S1" ] && [ -f "$FSA/mri/brain.mgz" ] || die "missing $S1 or $FSA (FreeSurfer sample data)"
in=$out/inputs
if [[ " $tools " == *" estimate_wm "* ]] && [ ! -f "$in/sd/fsavg/mri/transforms/talairach.lta" ]; then
    # mris_estimate_wm needs a subject dir: fsaverage brain as norm.mgz, identity
    # talairach (fsaverage is in mni305 space)
    FREESURFER_HOME=$H "$py" - "$FSA" "$fs" "$in/sd/fsavg" <<'PY' >>"$out/steps.log" 2>&1 || die "input preparation failed"
import os, sys, numpy as np, surfa as sf
fsa, fs, sd = sys.argv[1:4]
os.makedirs(f'{sd}/mri/transforms', exist_ok=True); os.makedirs(f'{sd}/surf', exist_ok=True)
norm = sf.load_volume(f'{fsa}/mri/brain.mgz'); norm.save(f'{sd}/mri/norm.mgz')
mni = sf.load_volume(f'{fs}/average/mni305.cor.mgz')
sf.Affine(np.eye(4), source=norm.geom, target=mni.geom, space='world').save(f'{sd}/mri/transforms/talairach.lta')
PY
fi

LCN=https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist
models=$out/models; mkdir -p "$models"
model() {  # model <name in $fs/models> <url>: prints the path, downloading it if needed
    local name=$1 url=$2
    if [ -e "$fs/models/$name" ]; then echo "$fs/models/$name"; return; fi
    if [ ! -e "$models/$name" ]; then
        log "downloading $url" >&2
        if [[ $url == *.tar.gz ]]; then
            curl -fL --retry 5 "$url" | tar -xzf - -C "$models" || { rm -rf "${models:?}/$name"; return 1; }
        else
            curl -fL --retry 5 -o "$models/$name.part" "$url" && mv "$models/$name.part" "$models/$name" || return 1
        fi
    fi
    echo "$models/$name"
}

# ------------------------------------------------------------------ tools
# cmd_<tool> prints the command; {H} = FREESURFER_HOME, {O} = output directory
cmd_synthstrip()  { echo "{H}/bin/mri_synthstrip -i $S1 -o {O}/stripped.mgz -m {O}/mask.mgz -t $threads"; }
# the tool segments a 96^3 patch; --center_crop centres it instead of registering to MNI152
cmd_pglands()     { echo "{H}/bin/mri_pglands_seg -i $S1 -o {O}/pglands.mgz --center_crop"; }
cmd_estimate_wm() { echo "cp -R $in/sd {O}/sd && SUBJECTS_DIR={O}/sd {H}/bin/mris_estimate_wm -s fsavg -d {O}/sd --hemi lh"; }
cmd_topofit()     { echo "{H}/bin/dsurffe fit-cortex --image $FSA/mri/brain.mgz --outdir {O} --io si --cpu --threads $threads --hemi lh"; }
cmd_wmh() {
    local m; m=$(model WMH-SynthSeg_v10_231110.pth "$LCN/WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth") || return 1
    # the tool reads the model from $FREESURFER_HOME/models: link it there when downloaded
    [ "$m" = "$fs/models/WMH-SynthSeg_v10_231110.pth" ] || link_model "$m" || return 1
    echo "{H}/bin/mri_WMHsynthseg --i $S1 --o {O}/wmh.mgz --device cpu --threads $threads"
}
cmd_recon_any() {
    local m; m=$(model recon-any "$LCN/recon-any_models/recon-any.tar.gz") || return 1
    echo "mkdir -p {O}/run/transforms {O}/stats && {H}/bin/fspython {H}/python/packages/recon-any/inference.py --input_image $S1 --output_dir {O}/run --model_path $m --case_type both --cpu --threads $threads"
}
cmd_super_synth() {
    local m; m=$(model SuperSynth_August_2025.pth "$LCN/SuperSynth_Iglesias_2025/SuperSynth_August_2025.pth") || return 1
    [ "$m" = "$fs/models/SuperSynth_August_2025.pth" ] || link_model "$m" || return 1
    echo "{H}/bin/mri_super_synth --i $S1 --o {O} --mode invivo --device cpu --threads $threads"
}
# a model downloaded to OUTDIR has to appear in {H}/models: needs a shadow tree
link_model() {
    local m=$1
    if [ "$H" = "$fs" ]; then
        [ -w "$fs/models" ] && { ln -sf "$m" "$fs/models/"; return; }
        log "$(basename "$m") is not in $fs/models and that directory is not writable: copy $m there" >&2
        return 1
    fi
    if [ -L "$H/models" ]; then
        rm "$H/models"; mkdir -p "$H/models"
        for e in "$fs"/models/*; do ln -s "$e" "$H/models/"; done
    fi
    ln -sf "$m" "$H/models/"
}
# files of the output dir that are copies of the inputs (not compared)
ignore_estimate_wm() { echo 'sd/fsavg/mri/(norm\.mgz|transforms/talairach\.lta)'; }

# ------------------------------------------------------------------ runner
group_mem_mb() {  # RSS + swap of a process group, MB
    local p t=0 r w
    for p in $(ps -A -o pid=,pgid= | awk -v g="$1" '$2==g{print $1}'); do
        read -r r w < <(awk '/^VmRSS:/{r=$2} /^VmSwap:/{w=$2} END{print r+0, w+0}' /proc/$p/status 2>/dev/null) || continue
        t=$(( t + ${r:-0} + ${w:-0} ))
    done
    echo $(( t / 1024 ))
}

echo "tool,run,exit,seconds,peak_ram_mb,killed,probe" >"$out/runs.csv"
run_one() {  # run_one <tool> <run> <command template>
    local tool=$1 run=$2 o=$out/outputs/$1/$2 lf=$out/logs/$1.$2
    rm -rf "$o"; mkdir -p "$o" "$out/logs"; : >"$lf.probe"
    local cmd=${3//\{H\}/$H}; cmd=${cmd//\{O\}/$o}
    log "run $tool/$run: $cmd"
    local start; start=$(date +%s.%N)
    (
        export FREESURFER_HOME=$H FREESURFER_HOME_FSPYTHON=$H PATH=$H/bin:$PATH
        export FS_LOCAL_PYTHONPATH=$out/site${FS_LOCAL_PYTHONPATH:+:$FS_LOCAL_PYTHONPATH}
        export ONEDNN_EQ_PROBE=$lf.probe ONEDNN_EQ_DISABLE=$([ "$run" = no-onednn ] && echo 1 || echo 0)
        cd "$o" && exec setsid bash -c "$cmd"
    ) >"$lf.log" 2>&1 </dev/null &
    local pid=$! peak=0 killed=no m
    sleep 0.5
    local pg; pg=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '); pg=${pg:-$pid}
    while kill -0 "$pid" 2>/dev/null; do
        m=$(group_mem_mb "$pg"); [ "${m:-0}" -gt "$peak" ] && peak=$m
        if [ "${m:-0}" -gt "$maxmem_mb" ]; then
            killed=yes; log "killing $tool/$run: ${m} MB > limit"
            kill -9 -- "-$pg" 2>/dev/null; kill -9 "$pid" 2>/dev/null; break
        fi
        sleep 1
    done
    wait "$pid"; local rc=$?
    local secs; secs=$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN{printf "%.0f", b-a}')
    local probe; probe=$(sort -u "$lf.probe" | tr '\n' ';' | tr ',' ' ')
    echo "$tool,$run,$rc,$secs,$peak,$killed,$probe" >>"$out/runs.csv"
    log "  exit $rc, ${secs} s, peak ${peak} MB${probe:+, $probe}"
    [ "$rc" = 0 ] || tail -5 "$lf.log" | sed 's/^/    /' | tee -a "$out/steps.log"
}

# ------------------------------------------------------------------ comparison
cat >"$out/compare.py" <<'PY'
"""compare.py <tool> <dir a> <dir b> <details.csv> [ignore regex]: prints a one-line summary."""
import os, re, sys
import numpy as np
import nibabel as nib

tool, da, db, details = sys.argv[1:5]
ignore = re.compile(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
rows, notes = [], []
n_files = n_identical = 0


def emit(f, metric, value):
    rows.append(f'{tool},{f},{metric},{value:.6g}' if isinstance(value, float) else f'{tool},{f},{metric},{value}')


def volume(f, a, b):
    if a.shape != b.shape:
        notes.append(f'{f}: shape {a.shape} vs {b.shape}'); emit(f, 'shape_mismatch', 1); return False
    if np.array_equal(a, b, equal_nan=True):
        return True
    def labels(x):
        return np.issubdtype(x.dtype, np.integer) or (
            bool(np.all(np.mod(x[::3, ::3, ::3], 1) == 0)) and np.unique(x[::3, ::3, ::3]).size < 300)
    if labels(a) and labels(b):
        a, b = a.astype(np.int64), b.astype(np.int64)
        diff = int((a != b).sum())
        dice = []
        for lab in np.union1d(np.unique(a), np.unique(b)):
            if lab == 0:
                continue
            x, y = a == lab, b == lab
            dice.append(2.0 * np.logical_and(x, y).sum() / (x.sum() + y.sum()))
        emit(f, 'voxels_different', diff); emit(f, 'voxels', a.size)
        if dice:
            emit(f, 'min_dice', float(min(dice)))
        notes.append(f'{f}: {diff} of {a.size} voxels differ'
                     + (f', min Dice {min(dice):.5f}' if dice else ''))
        return False
    a, b = a.astype(np.float64), b.astype(np.float64)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = np.abs(a[ok] - b[ok])
    rel = float(d.max() / max(np.abs(a[ok]).max(), 1e-12))
    emit(f, 'max_abs_diff', float(d.max())); emit(f, 'mean_abs_diff', float(d.mean()))
    emit(f, 'max_rel_diff', rel)
    if a[ok].std() > 0 and b[ok].std() > 0:
        emit(f, 'corr', float(np.corrcoef(a[ok], b[ok])[0, 1]))
    notes.append(f'{f}: max abs diff {rel:.1e} of the max value')
    return False


def surface(f, pa, pb):
    va, fa = nib.freesurfer.read_geometry(pa)
    vb, fb = nib.freesurfer.read_geometry(pb)
    if va.shape != vb.shape or not np.array_equal(fa, fb):
        notes.append(f'{f}: different topology'); emit(f, 'topology_mismatch', 1); return False
    if np.array_equal(va, vb):
        return True
    dist = np.linalg.norm(va - vb, axis=1)
    emit(f, 'max_vertex_dist_mm', float(dist.max())); emit(f, 'mean_vertex_dist_mm', float(dist.mean()))
    notes.append(f'{f}: max vertex distance {dist.max():.1e} mm')
    return False


for root, _, names in os.walk(da):
    for n in sorted(names):
        pa = os.path.join(root, n)
        f = os.path.relpath(pa, da)
        pb = os.path.join(db, f)
        if os.path.islink(pa) or f.endswith('.log') or (ignore and ignore.fullmatch(f)):
            continue  # logs, copies of the inputs
        n_files += 1
        if not os.path.exists(pb):
            notes.append(f'{f}: missing in the second run'); emit(f, 'missing', 1); continue
        try:
            if n.endswith(('.mgz', '.mgh', '.nii', '.nii.gz')):
                same = volume(f, np.asanyarray(nib.load(pa).dataobj), np.asanyarray(nib.load(pb).dataobj))
            else:
                try:
                    same = surface(f, pa, pb)
                except Exception:
                    with open(pa, 'rb') as x, open(pb, 'rb') as y:
                        same = x.read() == y.read()
                    if not same:
                        notes.append(f'{f}: bytes differ')
        except Exception as e:
            same = False; notes.append(f'{f}: {type(e).__name__}: {e}')
        emit(f, 'identical', same)
        n_identical += same

with open(details, 'a') as fh:
    fh.write(''.join(r + '\n' for r in rows))
if n_files == 0:
    print('no outputs')
else:
    print(f'{n_identical}/{n_files} files identical' + ('; ' + '; '.join(notes[:3]) if notes else ''))
PY

# ------------------------------------------------------------------ main
echo "tool,file,metric,value" >"$out/compare_details.csv"
: >"$out/summary.txt"
for t in $tools; do
    tmpl=$(cmd_$t) || { log "$t: skipped (model not available)"; printf '%s\t%s\n' "$t" "skipped: model not available" >>"$out/summary.txt"; continue; }
    run_one "$t" onednn "$tmpl"
    run_one "$t" no-onednn "$tmpl"
    rc_a=$(awk -F, -v t="$t" '$1==t && $2=="onednn"{print $3}' "$out/runs.csv")
    rc_b=$(awk -F, -v t="$t" '$1==t && $2=="no-onednn"{print $3}' "$out/runs.csv")
    if [ "$rc_a" = 0 ] && [ "$rc_b" = 0 ]; then
        res=$(FREESURFER_HOME=$H "$py" -I "$out/compare.py" "$t" "$out/outputs/$t/onednn" \
              "$out/outputs/$t/no-onednn" "$out/compare_details.csv" "$(ignore_$t 2>/dev/null)" 2>>"$out/steps.log") || res="comparison failed (see steps.log)"
    else
        res="not compared: a run failed (exit $rc_a / $rc_b)"
    fi
    log "$t: $res"
    printf '%s\t%s\n' "$t" "$res" >>"$out/summary.txt"
done

# ------------------------------------------------------------------ table
{
echo
echo "FreeSurfer: $(cat "$fs/build-stamp.txt" 2>/dev/null)   $(uname -m), $(nproc) cores, $((mem_total_mb / 1024)) GB RAM, $threads threads"
echo "onednn    = normal CPU run (oneDNN convolutions, fspylegacy.cpu_conv3d inactive)"
echo "no-onednn = oneDNN disabled: 3D convolutions through fspylegacy.cpu_conv3d (macOS arm64 path)"
echo
FREESURFER_HOME=$H "$py" -I - "$out/runs.csv" "$out/summary.txt" <<'PY'
import csv, sys
runs = {(r['tool'], r['run']): r for r in csv.DictReader(open(sys.argv[1]))}
summary = dict(line.rstrip('\n').split('\t', 1) for line in open(sys.argv[2]) if '\t' in line)
labels = {'synthstrip': 'mri_synthstrip', 'pglands': 'mri_pglands_seg', 'estimate_wm': 'mris_estimate_wm',
          'topofit': 'dsurffe fit-cortex', 'wmh': 'mri_WMHsynthseg', 'recon_any': 'recon-any',
          'super_synth': 'mri_super_synth'}

def cell(r):
    if r is None:
        return '-', '-', ''
    t = f"{int(r['seconds']):d} s"
    m = f"{int(r['peak_ram_mb']) / 1024:.1f} GB"
    flag = ''
    if r['killed'] == 'yes':
        flag = ' (killed: RAM limit)'
    elif r['exit'] != '0':
        flag = f" (exit {r['exit']})"
    if r['run'] == 'no-onednn' and 'slab_wrapper=True' not in r['probe'] and r['exit'] == '0':
        flag += ' (cpu_conv3d NOT active!)'
    return t, m, flag

head = ['Tool', 'oneDNN time', 'oneDNN RAM', 'no-oneDNN time', 'no-oneDNN RAM', 'Comparison of outputs']
rows = []
for tool, res in summary.items():
    ta, ma, fa = cell(runs.get((tool, 'onednn')))
    tb, mb, fb = cell(runs.get((tool, 'no-onednn')))
    rows.append([labels.get(tool, tool), ta + fa, ma, tb + fb, mb, res])
w = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
fmt = '| ' + ' | '.join('{:<%d}' % n for n in w) + ' |'
print(fmt.format(*head))
print('|' + '|'.join('-' * (n + 2) for n in w) + '|')
for r in rows:
    print(fmt.format(*r))
PY
echo
echo "Details: $out/runs.csv, $out/compare_details.csv, logs in $out/logs/"
} | tee "$out/table.md"
