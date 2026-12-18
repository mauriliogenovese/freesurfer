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
file=$(grep -E "$pattern" "$out/package-files.txt" | grep -E '\.(tar\.gz|deb)$' | head -1)
# updates script shipped next to the packages (e.g. fs820_updates.sh)
for u in $(grep -E '_updates\.sh$' "$out/package-files.txt"); do curl -fsSL "$base/$u" -o "$out/$u"; done
echo "package: $file" | tee -a "$out/summary.txt"
[ -n "$file" ] || { echo "no package matching $pattern"; exit 0; }
members=('*/python/scripts/*' '*/python/packages/fspylegacy/*' '*/etc/recon-config.yaml' '*/etc/global-expert-options*' '*/bin/recon-all' '*/bin/topofit' '*/bin/dsurffe' '*/python/packages/WMHSynthSeg/*.py'
         '*/python/packages/recon-any/*.py' '*/python/packages/SuperSynth/*.py' '*/python/packages/synthmorph/*.py'
         '*/python/packages/3d_photo_recon/scripts/*.py' '*/python/packages/ERC_bayesian_segmentation/scripts/*.py'
         '*/bin/mri_synth*' '*/bin/mri_easy*' '*/bin/mri_WMHsynthseg' '*/bin/mri_super_synth' '*/bin/run_recon-any'
         '*/bin/recon-all-clinical.sh' '*/bin/mris_estimate_wm' '*/bin/mri_pglands_seg' '*/bin/mri_sclimbic_seg'
         '*/bin/mri_segment_hypothalamic_subunits' '*/bin/mri_segment_thalamic_nuclei_dti_cnn'
         '*/bin/mris_register_josa' '*/bin/mri_exvivo_*' '*/bin/mri_histo_atlas_segment_fireants'
         '*/bin/fspython' '*/python/requirements*' '*/site-packages/deepsurfer/*.py')
if [[ $file == *.deb ]]; then
    curl -fL --retry 5 --retry-delay 10 -o "$work/fs.deb" "$base/$file"
    dpkg-deb -I "$work/fs.deb" >"$out/deb-info.txt" 2>&1
    dpkg-deb --fsys-tarfile "$work/fs.deb" \
        | tee >(tar -tv >"$out/tar-list.txt") \
        | tar -xf - -C "$work" --wildcards "${members[@]}" 2>"$out/tar-extract.err"
    rm -f "$work/fs.deb"
else
    curl -fL --retry 5 --retry-delay 10 "$base/$file" \
        | tee >(tar -tzv >"$out/tar-list.txt") \
        | tar -xzf - -C "$work" --wildcards "${members[@]}" 2>"$out/tar-extract.err"
fi
sleep 5
wc -l "$out/tar-list.txt" | tee -a "$out/summary.txt"
fs=$(dirname "$(find "$work" -type d -name scripts -path '*/python/scripts' | head -1)")
fs=$(dirname "$fs")
echo "fs: $fs" | tee -a "$out/summary.txt"
grep -E '/(models/|python/packages/[^/]+/?$|subjects/[^/]+/?$)' "$out/tar-list.txt" \
    | awk '{print $3, $6}' | grep -v pglands_seg_qa >"$out/models-and-subjects.txt"
# installed copies of the tools (follow symlinks)
mkdir -p "$out/installed"
for f in "$fs"/python/scripts/* "$fs"/python/packages/fspylegacy/* "$fs"/bin/*; do
    [ -f "$f" ] || continue
    n=$(echo "${f#$fs/}" | tr / _)
    cp -L "$f" "$out/installed/$n" 2>/dev/null
done
[ -d "$fs/python/lib" ] && cp -rL "$(find "$fs/python/lib" -type d -name deepsurfer | head -1)" "$out/installed/site_deepsurfer" 2>/dev/null
for d in WMHSynthSeg recon-any SuperSynth synthmorph 3d_photo_recon/scripts ERC_bayesian_segmentation/scripts; do
    [ -d "$fs/python/packages/$d" ] && cp -rL "$fs/python/packages/$d" "$out/installed/pkg_$(echo $d | tr / _)" 2>/dev/null
done
find "$out/installed" -size +2M -delete
gzip -9 "$out/tar-list.txt"
ls -la "$out/installed" | head -100
exit 0
