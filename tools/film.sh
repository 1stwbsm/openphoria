#!/usr/bin/env bash
# usage: tools/film.sh <scene> <out.mp4> [processes]
# Simulates a scene of film.mjs and renders it with Blender. MODEL=<file> uses other networks.
set -euo pipefail
here=$(dirname "$(realpath "$0")") out=$(realpath "$2") n=${3:-2} work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
node "$here/film.mjs" "$1" "$work/film.json"
pids=()
for i in $(seq "$n"); do
  blender -b --python-exit-code 1 --python "$here/film.py" -- "$work/film.json" "$work/film.mp4" --part "$i/$n" > "$work/$i.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { tail -n 20 "$work"/*.log; exit 1; }; done
ffmpeg -y -v error -framerate 60 -i "$work/film.mp4.frames/%05d.jpg" -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart "$out"
echo "wrote $out"
