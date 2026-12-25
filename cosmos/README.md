# Cosmos : reconstruction 3D animée d'une vidéo spatiale verticale

1080 × 1920, 30 i/s, 678 images (22,6 s), H.264. 18 plans et un écran de fin.

| Élément | Rôle |
|---|---|
| `render.py` | construit un plan dans Blender, le rend (Cycles) et le compose |
| `shots/s01.py` … `s18.py` | un fichier par plan : géométrie, matières, lumières, caméra, composition |
| `shots/base.py` | composition commune |
| `lib/core.py` | repère, caméra, palettes, lecture EXR |
| `lib/bl.py` | planètes, atmosphères, rochers, toiles en relief, matériaux |
| `lib/noise.py`, `lib/neb.py` | bruits 3D, nébuleuses, cumulus en sphères imbriquées |
| `lib/fx.py` | particules HDR avec traînées, halos, reflets, étalonnage |
| `end_card.py` | écran de fin vectoriel animé (pseudo en argument) |
| `export_particules.py` | scènes Blender de S01 et S02 |
| `assemble.sh` | assemblage des 678 images et de la bande-son |
| `blend/` | une scène Blender par plan, textures incluses |
| `docs/ANALYSE.md` | relevé plan par plan de la référence |

## Refaire un rendu

```bash
pip install bpy==5.3.1 numpy scipy numba opencv-python-headless OpenEXR
export COSMOS_WORK=/chemin/travail COSMOS_OUT=/chemin/travail/out
mkdir -p $COSMOS_WORK/rf && ffmpeg -i reference.mp4 $COSMOS_WORK/rf/%04d.png
COSMOS_W=540 python render.py S03 0,10,21     # essai rapide
python render.py S03 all --save               # plan complet en 1080 + .blend
python end_card.py @pseudo                    # Node + Playwright requis
./assemble.sh $COSMOS_OUT/1080 reference.mp4 final.mp4
```

## À savoir

- Les images de référence servent de guide de couleur : elles sont fortement floutées et seules les grandes masses de couleur et de lumière sont lues. Tout le détail visible est généré.
- Les nébuleuses sont des toiles en relief (vraie parallaxe), pas des volumes calculés par lancer de rayons.
- Les étoiles, l'intro (S01) et l'anneau de feu (S02) passent par le moteur de particules de `lib/fx.py`. Halos, reflets et étalonnage sont ajoutés après Blender : ouvrir un `.blend` ne montre donc pas l'image finale. `S02.blend` ne contient que l'anneau, pas la colonne de feu.
- La bande-son n'est pas dans ce dépôt.
- Police de l'écran de fin : Figtree (licence OFL, `lib/figtree-LICENSE.txt`).
