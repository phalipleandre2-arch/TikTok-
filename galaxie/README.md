# Origine

Film original de 26,4 s en 9:16 (1080 × 1920, 30 i/s), sans coupe : un nuage de gaz, l'allumage d'une étoile, une éclipse,
la galaxie entière, puis la chute dans le trou noir central. L'étincelle finale raccorde avec la première image, la vidéo boucle.

Tout est calculé, sans image ni son extérieur :

| Fichier | Rôle |
|---|---|
| `moteur.py` | bruit 3D, gaz volumétrique, disque, galaxie (1,5 million d'étoiles), géodésiques du trou noir, finition |
| `film.py` | caméras, lumières et transitions, calées sur 100 bpm (une mesure = 72 images) |
| `musique.py` | musique synthétisée en ré mineur |
| `assemble.sh` | images + musique vers MP4 |

```
pip install numpy scipy numba opencv-python-headless
python film.py images all --reprise
python musique.py musique.wav
./assemble.sh images musique.wav origine.mp4
```

`GALAXIE_W` règle la largeur (1080 par défaut), `GALAXIE_GAZ` la finesse de calcul du gaz (0.5 par défaut, 1 = natif).
