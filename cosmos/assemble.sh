#!/bin/bash
# assemble.sh <dossier out/1080> <vidéo de référence (piste son)> <sortie.mp4>
set -e; O=$(realpath "$1"); L=$(mktemp)
for s in S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12 S13 S14 S15 S16 S17 S18 END; do for p in $(ls "$O/$s" | grep -E '^[0-9]{3}\.png$' | sort); do echo "file '$O/$s/$p'"; echo "duration 0.0333333333"; done; done > "$L"
N=$(grep -c ^file "$L"); [ "$N" = 678 ] || { echo "attendu 678 images, trouvé $N"; exit 1; }
ffmpeg -v error -y -r 30 -f concat -safe 0 -i "$L" -i "$2" -map 0:v -map 1:a? -vf "setpts=N/(30*TB),format=yuv420p" -r 30 -frames:v 678 -c:v libx264 -preset slow -crf 15 -profile:v high -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a copy -movflags +faststart "$3"; rm "$L"
