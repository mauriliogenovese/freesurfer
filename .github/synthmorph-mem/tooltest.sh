#!/usr/bin/env bash
# Per-tool check of the Apple-silicon memory fixes on an official FreeSurfer package.
#
# Usage: tooltest.sh <group> <dist-dir-url> <file-regex> <outdir>
#
# For every case of <group> (see cases_<group> below) it runs the installed tool
# ("orig") and the same tool with this branch's patch applied ("patched"); on Linux
# also the patched tool with oneDNN disabled ("nomkldnn", the slab code path that
# macOS arm64 takes). Each run is watched: the process group is killed when its
# memory passes TT_MAXMEM_GB or its time passes TT_TIMEOUT seconds.
#
# The patched tree is a shadow FREESURFER_HOME: symlinks to the installed tree,
# except python/scripts and python/packages, which are copies with the patches of
# .github/synthmorph-mem/patches82 applied and fspylegacy/cpu_conv3d.py added.
#
# Output: <outdir>/runs.csv (one line per run), <outdir>/compare.csv (orig vs
# patched outputs on this machine), <outdir>/outputs/<case>/<variant>/ (outputs,
# uploaded as artifact for the cross-platform comparison), logs.
set -uo pipefail
group=$1 base=$2 pattern=$3
out=$(mkdir -p "$4" && cd "$4" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
os=$(uname -s)
work=${RUNNER_TEMP:-/tmp}/tt; mkdir -p "$work"
maxmem_gb=${TT_MAXMEM_GB:-40}
timeout_s=${TT_TIMEOUT:-2700}
if [ "$os" = Darwin ]; then ncpu=$(sysctl -n hw.ncpu); else ncpu=$(nproc); fi
T=${TT_THREADS:-$ncpu}

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$out/steps.log"; }

# On a 16 GB Linux runner a tool at ~15 GB starves the runner agent ("lost communication").
# Run everything below in a cgroup with memory.high = TT_CGROUP_GB: beyond that it is
# throttled and swaps (memory.max calls the OOM killer when reclaim lags behind).
if [ "$(uname)" = Linux ] && [ -n "${TT_CGROUP_GB:-}" ] && [ -f /sys/fs/cgroup/cgroup.controllers ]; then
    cg=/sys/fs/cgroup/tooltest
    if sudo mkdir -p $cg && echo "${TT_CGROUP_GB}G" | sudo tee $cg/memory.high >/dev/null \
            && echo $$ | sudo tee $cg/cgroup.procs >/dev/null; then
        log "cgroup $cg: memory.high $(cat $cg/memory.high), swap.max $(cat $cg/memory.swap.max 2>/dev/null)"
    else
        log "cgroup setup failed, running without RAM cap"
    fi
fi

# ------------------------------------------------------------------ install
fs=$work/freesurfer-8.2.0   # the updates script requires "8.2.0" in the path
install_fs() {
    local file= i
    for i in 1 2 3 4 5 6; do
        curl -fsSL --retry 5 --retry-all-errors "$base/" | grep -oE 'href="[^"]+"' | sed 's/href="//; s/"$//' >"$work/files.txt"
        file=$(grep -E "$pattern" "$work/files.txt" | head -1)
        [ -n "$file" ] && break
        log "index of $base/ not usable (attempt $i), retrying"; sleep 30
    done
    [ -n "$file" ] || { log "no package matching $pattern"; exit 1; }
    log "downloading $base/$file"
    local x=$work/x; mkdir -p "$x"
    if [[ $file == *.deb ]]; then
        curl -fL --retry 5 --retry-delay 10 -o "$work/fs.deb" "$base/$file" || { log "download failed"; exit 1; }
        dpkg-deb --fsys-tarfile "$work/fs.deb" | tar -xf - -C "$x" --wildcards \
            '*/bin/*' '*/lib/*' '*/python/*' '*/models/*' '*/etc/*' '*/subjects/fsaverage/*' \
            '*/subjects/sample-00*' '*/average/mni305.cor.mgz' '*/average/*.mgz' '*/SetUpFreeSurfer.sh' \
            '*/FreeSurferEnv.sh' '*/FreeSurferColorLUT.txt' '*/build-stamp.txt' '*/sources.sh' \
            || log "tar exit code non-zero"
        rm -f "$work/fs.deb"
    else
        curl -fL --retry 5 --retry-delay 10 -o "$work/fs.pkg" "$base/$file" || { log "download failed"; exit 1; }
        pkgutil --expand-full "$work/fs.pkg" "$x/pkg" || { log "pkgutil failed"; exit 1; }
        rm -f "$work/fs.pkg"
    fi
    local setup root
    setup=$(find "$x" -name SetUpFreeSurfer.sh -not -path '*/Scripts/*' | head -1)
    root=$(dirname "$setup")
    mv "$root" "$fs"
    rm -rf "$x"
    # drop what no case needs (disk)
    rm -rf "$fs"/subjects/{bert,cvs_avg35*,fsaverage[3-6],fsaverage_sym,V1_average,?h.EC_average} \
           "$fs"/trctrain "$fs"/matlab "$fs"/MCRv* 2>/dev/null
    log "installed $(cat "$fs/build-stamp.txt" 2>/dev/null) at $fs; $(du -sh "$fs" | cut -f1)"
}

apply_updates() {
    # Official post-release updates (fs820_updates.sh next to the packages).
    local u; u=$(grep -E '_updates\.sh$' "$work/files.txt" | head -1)
    [ -n "$u" ] || { log "no updates script"; return; }
    mkdir -p "$work/upd" && (
        cd "$work/upd" && curl -fsSL "$base/$u" -o upd.sh &&
        # it asks "Update ...? [Yy/Nn]" (read -n 1) for every file: answer y to all
        # finite input: BSD yes never exits when SIGPIPE is ignored (it hung the macOS jobs)
        printf 'y%.0s' $(seq 1 2000) | FREESURFER_HOME=$fs bash upd.sh
    ) >"$out/updates.log" 2>&1
    log "updates ($u): exit $?; $(grep -c 'Processing' "$out/updates.log") files processed"
    grep -E 'Processing|Error|Remarks|[Rr]eplac|Updat' "$out/updates.log" | tee -a "$out/steps.log"
}

[ -f "$fs/build-stamp.txt" ] || { install_fs; apply_updates; }
# FreeSurfer's csh scripts (mri_claustrum_seg, recon-all) need tcsh, not on GitHub's Ubuntu images
command -v tcsh >/dev/null || { sudo apt-get install -y -qq tcsh >/dev/null 2>&1 || true; log "tcsh: $(command -v tcsh)"; }

# group "equiv": onednn_equivalence.sh on the installed package (it builds its own patched
# tree); work files stay out of $out, only tables and logs are kept
if [ "$group" = equiv ]; then
    FREESURFER_HOME=$fs bash "$here/onednn_equivalence.sh" -o "$work/equiv" -m "$maxmem_gb" ${TT_CASES:-}
    rc=$?
    cp -r "$work/equiv/"{table.md,runs.csv,compare_details.csv,steps.log,logs} "$out/" 2>/dev/null
    cp "$work/equiv/table.md" "$out/summary.txt" 2>/dev/null
    exit $rc
fi

# ------------------------------------------------------------------ shadow tree
shadow=$work/shadow/freesurfer-8.2.0
make_shadow() {
    rm -rf "$work/shadow"; mkdir -p "$shadow/python"
    for e in "$fs"/* "$fs"/.[!.]*; do
        [ -e "$e" ] || continue
        [ "$(basename "$e")" = python ] || ln -s "$e" "$shadow/"
    done
    for e in "$fs"/python/*; do
        case $(basename "$e") in
            scripts|packages) cp -RL "$e" "$shadow/python/" ;;
            *) ln -s "$e" "$shadow/python/" ;;
        esac
    done
    mkdir -p "$shadow/python/packages/fspylegacy"
    [ -f "$shadow/python/packages/fspylegacy/__init__.py" ] || : >"$shadow/python/packages/fspylegacy/__init__.py"
    cp "$repo/python/fspylegacy/cpu_conv3d.py" "$shadow/python/packages/fspylegacy/"
    local p rc=0
    for p in "$here"/patches82/*.patch; do
        if (cd "$shadow" && patch -p0 --forward -s <"$p") >>"$out/patch.log" 2>&1; then
            echo "applied $(basename "$p")" >>"$out/patch.log"
        else
            rc=1; log "PATCH FAILED: $(basename "$p")"
        fi
    done
    (cd "$fs" && for f in python/scripts/* python/packages/*/*.py python/packages/*/*/*.py; do
        [ -f "$f" ] && ! cmp -s "$f" "$shadow/$f" && echo "$f"; done) >"$out/patched-files.txt"
    log "shadow tree ready; patched files: $(wc -l <"$out/patched-files.txt") (patch rc $rc)"
}
make_shadow

# sitecustomize hooks, enabled per run through FS_LOCAL_PYTHONPATH
mkdir -p "$work/site/nomkldnn" "$work/site/hidegpu"
cat >"$work/site/nomkldnn/sitecustomize.py" <<'PY'
import torch
torch.backends.mkldnn.enabled = False
PY
cat >"$work/site/hidegpu/sitecustomize.py" <<'PY'
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
PY

# ------------------------------------------------------------------ inputs
in=$work/inputs; mkdir -p "$in"
S1=$fs/subjects/sample-001.mgz
S2=$fs/subjects/sample-002.mgz
FSA=$fs/subjects/fsaverage
export FS_FREESURFERENV_NO_OUTPUT=1
py=$fs/bin/fspython
prepare_inputs() {
    FREESURFER_HOME=$fs "$py" - "$FSA" "$in" "$fs" <<'PY' >"$out/inputs.log" 2>&1
import sys, os, numpy as np, surfa as sf
fsa, out, fs = sys.argv[1:4]
t1 = sf.load_volume(f'{fsa}/mri/T1.mgz')
aseg = sf.load_volume(f'{fsa}/mri/aseg.mgz')
# fake DTI for the thalamus CNN: FA from T1 intensities, V1 a smooth unit field
rng = np.random.default_rng(0)
fa = t1.new(np.clip(t1.data / 255.0, 0, 1).astype('float32'))
v = rng.normal(size=t1.shape[:3] + (3,)).astype('float32')
v /= np.linalg.norm(v, axis=-1, keepdims=True)
fa.save(f'{out}/fa.mgz'); t1.new(v).save(f'{out}/v1.mgz')
# 128^3 central crop (claustrum direct mode works on crops)
c = [s // 2 for s in t1.shape[:3]]
t1[c[0]-64:c[0]+64, c[1]-64:c[1]+64, c[2]-64:c[2]+64].save(f'{out}/T1_crop128.mgz')
# subject dir for mris_estimate_wm: fsaverage is in mni305 space -> identity talairach
sd = f'{out}/sd/fsavg'
os.makedirs(f'{sd}/mri/transforms', exist_ok=True); os.makedirs(f'{sd}/surf', exist_ok=True)
norm = sf.load_volume(f'{fsa}/mri/brain.mgz'); norm.save(f'{sd}/mri/norm.mgz')
mni = sf.load_volume(f'{fs}/average/mni305.cor.mgz')
sf.Affine(np.eye(4), source=norm.geom, target=mni.geom, space='world').save(f'{sd}/mri/transforms/talairach.lta')
print('inputs ok')
PY
    log "inputs: $(tail -1 "$out/inputs.log")"
}
[ -f "$in/fa.mgz" ] || prepare_inputs

fetch_model() {  # fetch_model <url> <dest> ; tar.gz archives are extracted in models/
    local url=$1 dest=$2
    [ -e "$fs/models/$dest" ] && return 0
    log "fetching $url"
    if [[ $url == *.tar.gz ]]; then
        curl -fL --retry 5 "$url" | tar -xzf - -C "$fs/models" || log "fetch failed: $url"
    else
        curl -fL --retry 5 -o "$fs/models/$dest" "$url" || log "fetch failed: $url"
    fi
    ls -la "$fs/models/$dest" >>"$out/steps.log" 2>&1
}
LCN=https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist

# ------------------------------------------------------------------ cases
# Each case: "<id>|<kind>|<variants>|<command with {H} = FREESURFER_HOME, {O} = output dir>"
# kind: tf or torch (sets the default variants); variants override when not empty.
# mris_register_josa ends with mris_remove_intersection, which needs a FreeSurfer license
# (not in CI): this stand-in keeps the network output (sphere.reg before that cleanup)
mkdir -p "$in/shim" && printf '#!/bin/sh\ncp "$1" "$2"\n' >"$in/shim/mris_remove_intersection" && chmod +x "$in/shim/mris_remove_intersection"

cases_tf_a() {
cat <<EOF
synthseg_cpu|tf||{H}/bin/mri_synthseg --i $S1 --o {O}/seg.mgz --cpu --threads $T
synthseg_parc_robust_cpu|tf||{H}/bin/mri_synthseg --i $S1 --o {O}/seg.mgz --parc --robust --cpu --threads $T
synthsr_cpu|tf||{H}/bin/mri_synthsr --i $S1 --o {O}/sr.mgz --cpu --threads $T
synthsr_default|tf|orig|{H}/bin/mri_synthsr --i $S1 --o {O}/sr.mgz --threads $T
synthsr_hyperfine_cpu|tf||{H}/bin/mri_synthsr_hyperfine --t1 $S1 --t2 $S2 --o {O}/sr.mgz --cpu --threads $T
synth_surf_cpu|tf||mkdir -p {O}/transforms && {H}/bin/fspython {H}/python/scripts/mri_synth_surf.py --subject_mri_dir {O} --input_image $FSA/mri/orig.mgz --input_synthseg $FSA/mri/aparc+aseg.mgz --model_file {H}/models/synthsurf_v10_230420.h5 --cpu --threads $T --pad 5
EOF
}
cases_tf_b() {
cat <<EOF
synthmorph_affine|tf||{H}/bin/mri_synthmorph register -m affine -t {O}/aff.lta -o {O}/moved.mgz $S1 $fs/average/mni305.cor.mgz -j $T
hypothalamic_cpu|tf||{H}/bin/mri_segment_hypothalamic_subunits --i $S1 --o {O}/hypo.mgz --cpu --threads $T
thalamic_dti_cpu|tf||{H}/bin/mri_segment_thalamic_nuclei_dti_cnn --t1 $FSA/mri/T1.mgz --aseg $FSA/mri/aseg.mgz --fa $in/fa.mgz --v1 $in/v1.mgz --o {O}/thal.mgz --cpu --threads $T
sclimbic|tf||{H}/bin/mri_sclimbic_seg --i $S1 --o {O}/sclimbic.mgz --conform --threads $T
easyreg|tf||{H}/bin/mri_easyreg --ref $S1 --flo $S2 --ref_seg {O}/ref_seg.mgz --flo_seg {O}/flo_seg.mgz --flo_reg {O}/flo_reg.mgz --threads $T
claustrum_direct|tf|orig hidegpu|{H}/bin/mri_claustrum_seg --threads $T --direct $in/T1_crop128.mgz {O}/claustrum.mgz
josa|tf|orig hidegpu|PATH=$in/shim:$PATH {H}/bin/mris_register_josa -h lh -m {H}/models/mris_register_josa_20241121_lh.h5 -S $FSA/surf/lh.sulc -C $FSA/surf/lh.curv -H $FSA/surf/lh.inflated.H -t $FSA/surf/lh.sphere -o {O}/lh.sphere.reg -T $T
exvivo_strip|tf|orig hidegpu|{H}/bin/mri_exvivo_strip -i $FSA/mri/orig.mgz -o {O}/strip.mgz --hemi lh
EOF
}
cases_synthmorph_joint() {
cat <<EOF
synthmorph_joint|tf||{H}/bin/mri_synthmorph register -m joint -o {O}/moved.mgz $S1 $fs/average/mni305.cor.mgz -j $T
EOF
}
cases_torch_a() {
cat <<EOF
synthstrip|torch||{H}/bin/mri_synthstrip -i $S1 -m {O}/mask.mgz -t $T
pglands|torch||{H}/bin/mri_pglands_seg -i $S1 -o {O}/pglands.mgz --center_crop
topofit_estimate_wm|torch||cp -R $in/sd {O}/sd && {H}/bin/mris_estimate_wm -s fsavg -d {O}/sd --hemi lh
dsurffe_topofit|torch||{H}/bin/dsurffe fit-cortex --image $FSA/mri/brain.mgz --outdir {O} --io si --cpu --threads $T --hemi lh
EOF
}
cases_torch_b() {
# 128^3 crop: at full size these need ~30 GB even with the fix (activations), more than a
# 16 GB Linux runner survives; the crop still makes the unfixed vol2col buffer >10 GB
cat <<EOF
wmh_synthseg|torch||{H}/bin/mri_WMHsynthseg --i $in/T1_crop128.mgz --o {O}/wmh.mgz --device cpu --threads $T
recon_any|torch||mkdir -p {O}/transforms {O}/../stats && {H}/bin/fspython {H}/python/packages/recon-any/inference.py --input_image $in/T1_crop128.mgz --output_dir {O} --model_path $fs/models/recon-any --case_type both --cpu --threads $T
super_synth|torch||{H}/bin/mri_super_synth --i $in/T1_crop128.mgz --o {O} --mode invivo --device cpu --threads $T
EOF
}

# harness self-test: a 1 GB allocation and one that trips the watchdog
cases_selftest() {
cat <<EOF
alloc1g|torch||{H}/bin/fspython -c "import numpy as np, nibabel as nib, os; a=np.ones((1024,1024,128),'float64'); nib.save(nib.MGHImage(np.ones((8,8,8),'int32'), np.eye(4)), os.path.join('{O}','lab.mgz'))"
hog|tf|orig|{H}/bin/fspython -c "import time; x=[bytearray(256*2**20) for _ in range(40)]; time.sleep(30)"
EOF
}

case $group in
    torch_b)
        fetch_model "$LCN/WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth" WMH-SynthSeg_v10_231110.pth
        fetch_model "$LCN/recon-any_models/recon-any.tar.gz" recon-any
        fetch_model "$LCN/SuperSynth_Iglesias_2025/SuperSynth_August_2025.pth" SuperSynth_August_2025.pth ;;
esac

# ------------------------------------------------------------------ runner
# Memory of a process group: macOS footprint (top 'mem') or Linux RSS, summed.
group_mem_mb() {
    local pg=$1
    if [ "$os" = Darwin ]; then
        # footprint-like 'mem' column of top for every process of the group
        local pids; pids=$(ps -A -o pid=,pgid= | awk -v g="$pg" '$2==g{printf "%s ", $1}')
        [ -n "$pids" ] || { echo 0; return; }
        top -l 1 -stats pid,mem 2>/dev/null | awk -v pids=" $pids" '
            $1 ~ /^[0-9]+$/ && index(pids, " " $1 " ") {
              v=$2; sub(/[+-]$/, "", v); u=substr(v,length(v)); n=v+0;
              if(u=="K")n/=1024; else if(u=="G")n*=1024; else if(u=="B")n/=1048576; s+=n }
            END { printf "%d", s }'
    else
        # RSS + swapped-out pages (the cgroup's memory.high pushes the excess to swap)
        local p t=0 r w
        for p in $(ps -A -o pid=,pgid= | awk -v g="$pg" '$2==g{print $1}'); do
            read -r r w < <(awk '/^VmRSS:/{r=$2} /^VmSwap:/{w=$2} END{print r+0, w+0}' /proc/$p/status 2>/dev/null) || continue
            t=$(( t + ${r:-0} + ${w:-0} ))
        done
        echo $(( t / 1024 ))
    fi
}

echo "group,case,variant,exit,seconds,peak_mem_mb,killed,time_maxrss_mb,time_peak_footprint_mb,machine" >"$out/runs.csv"
run_one() {  # run_one <case> <variant> <command template>
    local c=$1 v=$2 tmpl=$3 H=$fs site=
    case $v in
        patched) H=$shadow ;;
        nomkldnn) H=$shadow; site=$work/site/nomkldnn ;;
        hidegpu) site=$work/site/hidegpu ;;
        orignomkldnn) site=$work/site/nomkldnn ;;
    esac
    local o=$out/outputs/$c/$v; mkdir -p "$o"
    local cmd=${tmpl//\{H\}/$H}; cmd=${cmd//\{O\}/$o}
    local lf=$out/logs/$c.$v; mkdir -p "$out/logs"
    log "run $c/$v: $cmd"
    local start; start=$(date +%s)
    (
        # FREESURFER_HOME_FSPYTHON is set by SetUpFreeSurfer.sh (mri_pglands_seg needs it)
        export FREESURFER_HOME=$H FREESURFER_HOME_FSPYTHON=$H SUBJECTS_DIR=$in/sd
        [ -n "$site" ] && export FS_LOCAL_PYTHONPATH=$site
        export PATH=$H/bin:$PATH
        cd "$o" || exit 1
        # new process group so the watchdog can kill everything the tool spawns
        if [ "$os" = Darwin ]; then
            exec perl -e 'setpgrp(0,0); exec @ARGV' /usr/bin/time -l bash -c "$cmd"
        else
            exec setsid /usr/bin/time -v bash -c "$cmd"
        fi
    ) >"$lf.log" 2>"$lf.time.txt" &
    local pid=$! peak=0 killed= m
    sleep 1
    local pg; pg=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$pg" ] && [ "$pg" != "$$" ] || pg=$pid
    echo "t_s,mem_mb" >"$lf.mem.csv"
    while kill -0 "$pid" 2>/dev/null; do
        m=$(group_mem_mb "$pg"); m=${m:-0}
        [ "$m" -gt "$peak" ] && peak=$m
        local t=$(( $(date +%s) - start ))
        echo "$t,$m" >>"$lf.mem.csv"
        if [ "$m" -gt $(( maxmem_gb * 1024 )) ]; then killed=mem; fi
        if [ "$t" -gt "$timeout_s" ]; then killed=time; fi
        if [ -n "$killed" ]; then
            log "killing $c/$v ($killed: ${m} MB after ${t}s)"
            kill -9 -- "-$pg" 2>/dev/null; kill -9 "$pid" 2>/dev/null
            break
        fi
        sleep 2
    done
    wait "$pid"; local rc=$?
    local dur=$(( $(date +%s) - start )) trss tfp
    if [ "$os" = Darwin ]; then
        trss=$(awk '/maximum resident set size/{printf "%d", $1/1048576}' "$lf.time.txt")
        tfp=$(awk '/peak memory footprint/{printf "%d", $1/1048576}' "$lf.time.txt")
    else
        trss=$(awk -F: '/Maximum resident set size/{printf "%d", $2/1024}' "$lf.time.txt"); tfp=NA
    fi
    echo "$group,$c,$v,$rc,$dur,$peak,${killed:-no},${trss:-NA},${tfp:-NA},$(uname -m)" | tee -a "$out/runs.csv"
    tail -5 "$lf.log" >>"$out/steps.log"
    grep -iE 'error|Traceback|OOM|ResourceExhausted|Killed' "$lf.log" | tail -3 >>"$out/steps.log"
}

compare() {  # compare <case> <variant a> <variant b>
    local a=$out/outputs/$1/$2 b=$out/outputs/$1/$3
    [ -d "$a" ] && [ -d "$b" ] || return
    FREESURFER_HOME=$fs "$py" -I "$here/tt_compare.py" "$1" "$2" "$3" "$a" "$b" >>"$out/compare.csv" 2>>"$out/compare.err"
}

echo "case,a,b,file,kind,metric,value" >"$out/compare.csv"
"cases_$group" | while IFS='|' read -r c kind variants tmpl; do
    [ -n "$c" ] || continue
    if [ -n "${TT_CASES:-}" ] && ! echo " $TT_CASES " | grep -q " $c "; then continue; fi
    if [ -z "$variants" ]; then
        variants="orig patched"
        [ "$kind" = torch ] && [ "$os" = Linux ] && variants="orig patched nomkldnn orignomkldnn"
        # the unfixed slow_conv3d path wants tens of GB and swaps the runner to death:
        # skip it for torch_b and for targeted reruns (TT_CASES), it was measured in full runs
        { [ "$group" = torch_b ] || [ -n "${TT_CASES:-}" ]; } && variants=${variants/ orignomkldnn/}
    fi
    for v in $variants; do run_one "$c" "$v" "$tmpl" </dev/null; done
    for v in $variants; do [ "$v" = orig ] || compare "$c" orig "$v"; done
done
log "done"
cat "$out/runs.csv"
exit 0
