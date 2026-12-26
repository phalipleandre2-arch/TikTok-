#!/bin/bash
# assemble.sh <dossier d'images> <musique.wav> <sortie.mp4>
set -e; N=$(ls "$1"/[0-9][0-9][0-9][0-9].png | wc -l); [ "$N" = 792 ] || { echo "attendu 792 images, trouvé $N"; exit 1; }
ffmpeg -v error -y -framerate 30 -i "$1/%04d.png" -i "$2" -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -preset ${PRESET:-slow} -crf ${CRF:-20} -profile:v high -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -c:a aac -b:a 256k -movflags +faststart -shortest "$3"
