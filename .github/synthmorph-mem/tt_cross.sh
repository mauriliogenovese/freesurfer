#!/usr/bin/env bash
# Compare tool-test outputs across platforms: Linux "orig" (installed tool, oneDNN)
# is the reference for every macOS arm64 variant of the same case.
# Usage: tt_cross.sh <artifacts dir> <outdir>
set -uo pipefail
art=$1; out=$2; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
echo "case,a,b,file,kind,metric,value" >"$out/cross.csv"
for lin in "$art"/tt-*-linux "$art"/tt-*-linuxb; do
    [ -d "$lin" ] || continue
    g=$(basename "$lin"); g=${g#tt-}; g=${g%-linux*}
    for refcase in "$lin"/*/outputs/*/orig; do
        [ -d "$refcase" ] || continue
        c=$(basename "$(dirname "$refcase")")
        [ -n "$(ls -A "$refcase")" ] || continue   # no reference output (e.g. a later rerun has it)
        for mac in "$art"/tt-"$g"-macos-*; do
            [ -d "$mac" ] || continue
            r=${mac##*-macos-}
            for v in "$mac"/*/outputs/"$c"/*; do
                [ -d "$v" ] || continue
                python3 "$here/tt_compare.py" "$c" linux:orig "macos-$r:$(basename "$v")" "$refcase" "$v" >>"$out/cross.csv" 2>>"$out/cross.err"
            done
        done
    done
done
# runs of every job, for a single table
for f in "$art"/tt-*/*/runs.csv; do tail -n +2 "$f" | sed "s#^#$(basename "$(dirname "$(dirname "$f")")"),#"; done >"$out/all-runs.csv"
wc -l "$out"/*.csv
