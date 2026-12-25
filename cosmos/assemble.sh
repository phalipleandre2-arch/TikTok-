#!/bin/bash
# assemble.sh <dossier out/2160> <vidéo dont on reprend le son> <sortie.mp4>
# 18 plans, 558 images, 18,6 s, sans aucun logo.
set -e; O=$(realpath "$1"); L=$(mktemp)
for s in S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12 S13 S14 S15 S16 S17 S18; do for p in $(ls "$O/$s" | grep -E '^[0-9]{3}\.png$' | sort); do echo "file '$O/$s/$p'"; done; done > "$L"
N=$(grep -c ^file "$L"); [ "$N" = 558 ] || { echo "attendu 558 images, trouvé $N"; exit 1; }
ffmpeg -v error -y -r 30 -f concat -safe 0 -i "$L" -i "$2" -map 0:v -map 1:a? -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -r 30 -frames:v 558 -t 18.6 \
  -c:v libx264 -preset ${PRESET:-medium} -crf ${CRF:-17} -profile:v high -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -af "afade=t=out:st=17.9:d=0.7" -c:a aac -b:a 192k -movflags +faststart "$3"; rm "$L"
