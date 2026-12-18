#!/usr/bin/env bash
# List the contents of the FreeSurfer package and extract the installed scripts of
# the deep-learning tools, to compare them with the repository and to know which
# models and test subjects the package ships.
# Usage: inventory.sh <dist-dir-url> <file-regex> <outdir>
set -uo pipefail
base=$1; pattern=$2
out=$(mkdir -p "$3" && cd "$3" && pwd)
work=${RUNNER_TEMP:-/tmp}/invwork; mkdir -p "$work"
curl -fsSL --retry 5 "$base/" -o "$work/index.html" || echo "cannot fetch $base/" | tee -a "$out/summary.txt"
cp "$work/index.html" "$out/index.html" 2>/dev/null
# versions available on the distribution server
curl -fsSL --retry 5 "$(dirname "$base")/" | grep -oE 'href="[^"]+"' | sed 's/href="//; s/"$//' >"$out/dist-versions.txt"
grep -oE 'href="[^"]+"' "$work/index.html" | sed 's/href="//; s/"$//' >"$out/package-files.txt"
file=$(grep -oE 'href="[^"]+"' "$work/index.html" | sed 's/href="//; s/"$//' | grep -E "$pattern" | grep -E '\.tar\.gz$' | head -1)
echo "package: $file" | tee -a "$out/summary.txt"
[ -n "$file" ] || { echo "no package matching $pattern"; exit 0; }
members=('*/python/scripts/*' '*/python/packages/fspylegacy/*' '*/python/packages/WMHSynthSeg/*.py'
         '*/python/packages/recon-any/*.py' '*/python/packages/SuperSynth/*.py' '*/python/packages/synthmorph/*.py'
         '*/python/packages/3d_photo_recon/scripts/*.py' '*/python/packages/ERC_bayesian_segmentation/scripts/*.py'
         '*/bin/mri_synth*' '*/bin/mri_easy*' '*/bin/mri_WMHsynthseg' '*/bin/mri_super_synth' '*/bin/run_recon-any'
         '*/bin/recon-all-clinical.sh' '*/bin/mris_estimate_wm' '*/bin/mri_pglands_seg' '*/bin/mri_sclimbic_seg'
         '*/bin/mri_segment_hypothalamic_subunits' '*/bin/mri_segment_thalamic_nuclei_dti_cnn'
         '*/bin/mris_register_josa' '*/bin/mri_exvivo_*' '*/bin/mri_histo_atlas_segment_fireants'
         '*/bin/fspython' '*/python/requirements*')
curl -fL --retry 5 --retry-delay 10 "$base/$file" \
    | tee >(tar -tzv >"$out/tar-list.txt") \
    | tar -xzf - -C "$work" --wildcards "${members[@]}" 2>"$out/tar-extract.err"
sleep 5
wc -l "$out/tar-list.txt" | tee -a "$out/summary.txt"
fs=$(dirname "$(find "$work" -type d -name python -path '*/freesurfer/python' | head -1)")
echo "fs: $fs" | tee -a "$out/summary.txt"
grep -E ' freesurfer/(models|python/packages/[^/]+/?$|subjects/[^/]+/?$|subjects/bert/(mri|surf)/)' "$out/tar-list.txt" \
    | awk '{print $3, $6}' >"$out/models-and-subjects.txt"
# installed copies of the tools (follow symlinks)
mkdir -p "$out/installed"
for f in "$fs"/python/scripts/* "$fs"/python/packages/fspylegacy/* "$fs"/bin/*; do
    [ -f "$f" ] || continue
    n=$(echo "${f#$fs/}" | tr / _)
    cp -L "$f" "$out/installed/$n" 2>/dev/null
done
for d in WMHSynthSeg recon-any SuperSynth synthmorph 3d_photo_recon/scripts ERC_bayesian_segmentation/scripts; do
    [ -d "$fs/python/packages/$d" ] && cp -rL "$fs/python/packages/$d" "$out/installed/pkg_$(echo $d | tr / _)" 2>/dev/null
done
find "$out/installed" -size +2M -delete
gzip -9 "$out/tar-list.txt"
ls -la "$out/installed" | head -100
exit 0
