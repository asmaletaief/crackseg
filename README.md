# CrackSeg : segmentation et mesure de fissures avec YOLO11n-seg

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asmaletaief/crackseg/blob/main/CrackSeg_YOLO11.ipynb)

Projet de **vision par ordinateur avancée** (3ᵉ année cycle ingénieur en informatique, FIA3-GL-AL, groupe 2, année 2026–2027).

À partir d'une simple photo de mur, de route ou de dalle en béton, CrackSeg :

1. **segmente** chaque fissure au pixel près avec un modèle YOLO11n-seg ;
2. **mesure** les fissures (surface, longueur, largeur maximale) ;
3. **estime** un niveau de sévérité (Faible, Moyenne ou Grave) ;
4. **affiche** le tout dans une interface web Gradio.

---

## Sommaire

- [Problème traité](#problème-traité)
- [Approche](#approche)
- [Dataset](#dataset)
- [Installation et exécution](#installation-et-exécution)
- [Structure du dépôt](#structure-du-dépôt)
- [Résultats](#résultats)
- [Difficultés rencontrées](#difficultés-rencontrées)
- [Limites et perspectives](#limites-et-perspectives)
- [Références](#références)
- [Auteure](#auteure)

---

## Problème traité

L'inspection des infrastructures (routes, ponts, bâtiments) se fait encore largement à l'œil nu. C'est une méthode lente et coûteuse, parfois dangereuse, et subjective. CrackSeg propose une aide automatique pour repérer et quantifier les fissures.

| | |
|---|---|
| **Entrée** | Une photo RGB d'une surface, de taille quelconque |
| **Sortie** | Le masque de chaque fissure et un rapport : surface (%), longueur (px), largeur max (px), sévérité |

**Difficultés principales :**
- les fissures sont très fines (quelques pixels) ;
- le fond occupe la grande majorité de l'image ;
- des ombres, taches, joints et textures du béton ressemblent à des fissures.

---

## Approche

```
Photo ──► Prétraitement ──► YOLO11n-seg ──► Union des masques ──► Mesures ──► Rapport
          640×640, RGB→BGR   boîtes + masques                     squelette,
                                                                  distance au bord
```

- **Modèle :** YOLO11n-seg (Ultralytics), pré-entraîné sur COCO puis ré-entraîné sur une seule classe : `crack` (transfer learning).
- **Architecture :** un backbone extrait des cartes à 3 échelles (80², 40², 20² pour une entrée de 640 px). Un neck FPN + PAN les fusionne. La tête de segmentation prédit des boîtes, des scores et 32 coefficients, combinés à 32 masques prototypes de 160×160.
- **Fonction de perte :** localisation (CIoU + DFL), classification (BCE) et segmentation (BCE par pixel).

### Nos apports

| Apport | Description |
|---|---|
| Baselines classiques | Otsu + ouverture, égalisation d'histogramme + Otsu, Canny + morphologie (méthodes des TP), comparées à YOLO par IoU pixel |
| Module de mesure | Longueur par squelettisation, largeur max par transformée de distance, surface en % de l'image |
| Sévérité | Faible si largeur < 6 px et surface < 1 %, Moyenne si largeur < 15 px et surface < 5 %, Grave sinon |
| Augmentations | Retournements horizontal et vertical, rotation ±10°, variation de luminosité |
| Démo | Interface Gradio avec seuil de confiance réglable |
| Robustesse | Vérification du GPU au démarrage, chemin des résultats lu dynamiquement |

---

## Dataset

| | |
|---|---|
| **Nom** | Crack Segmentation Dataset (`crack-seg.yaml`, Ultralytics, issu de Roboflow) |
| **Lien** | https://docs.ultralytics.com/datasets/segment/crack-seg/ |
| **Licence** | Domaine public |
| **Taille** | 4 029 images, 1 classe |
| **Découpage** | 3 717 entraînement / 200 validation / 112 test |
| **Annotations** | Polygones au format YOLO-seg |

Le dataset est **téléchargé automatiquement** au premier lancement de l'entraînement.

---

## Installation et exécution

### Option 1 : Google Colab (recommandée)

1. Cliquer sur le badge **Open in Colab** en haut de cette page.
2. Choisir **Exécution → Modifier le type d'exécution → GPU T4**.
3. Exécuter les cellules dans l'ordre (entraînement : environ 20 minutes).

### Option 2 : en local

```bash
git clone https://github.com/asmaletaief/crackseg.git
cd crackseg
pip install -r requirements.txt
```

Entraînement :

```python
from ultralytics import YOLO
model = YOLO("yolo11n-seg.pt")
model.train(data="crack-seg.yaml", epochs=20, imgsz=640, batch=16, device=0,
            fliplr=0.5, flipud=0.5, degrees=10, hsv_v=0.4)
```

Lancer la démo avec le modèle fourni :

```bash
python app.py
```

---

## Structure du dépôt

```
crackseg/
├── CrackSeg_YOLO11.ipynb   # notebook complet : entraînement, évaluation, baselines, démo
├── app.py                  # application Gradio
├── postprocess.py          # mesure des fissures et calcul de la sévérité
├── requirements.txt        # dépendances
├── best.pt                 # poids du modèle entraîné
└── README.md
```

---

## Résultats

Évaluation sur les **112 images de test**, jamais vues pendant l'entraînement.

| Métrique | Valeur |
|---|---|
| mAP50 (masques) | [à compléter] |
| mAP50-95 (masques) | [à compléter] |
| mAP50 (boîtes) | [à compléter] |

| Méthode | IoU pixel moyen |
|---|---|
| Otsu + ouverture | [à compléter] |
| Égalisation + Otsu | [à compléter] |
| Canny + morphologie | [à compléter] |
| **YOLO11n-seg** | **[à compléter]** |

**Exemple réel (fissure murale)**, score de confiance de 0,73 :

| Surface | Longueur | Largeur max | Sévérité |
|---|---|---|---|
| 2,57 % | 1 780 px | 37,8 px | Grave |

> Les mesures sont exprimées en pixels. La sévérité est une règle heuristique, pas une évaluation structurelle certifiée.

---

## Difficultés rencontrées

| Problème | Cause | Solution |
|---|---|---|
| Entraînement très lent (`GPU_mem 0G`, 19 s/itération) | Colab exécuté sur processeur | Passage en GPU T4, avec un `assert torch.cuda.is_available()` en tête du notebook |
| `FileNotFoundError` sur `runs/crack/weights/best.pt` | Les versions récentes d'Ultralytics enregistrent dans `runs/segment/...` | Chemin lu via `model.trainer.save_dir` |
| Aucune détection sur certains murs peints | Scores faibles (0,12 à 0,20), images différentes du dataset | Seuil de confiance abaissé et rendu réglable dans l'interface |
| Faux positifs sur les joints de dalle | Texture et contraste proches de ceux d'une fissure | À tester : seuil choisi sur la validation, filtrage des petits composants |

---

## Limites et perspectives

- Valider les résultats sur davantage d'images réelles (murs peints, ponts).
- Réduire les faux positifs (joints, ombres).
- Convertir les pixels en millimètres grâce à une mire de calibration (paramètre `px_to_mm` déjà prévu).
- Entraîner plus longtemps et tester un modèle plus grand (`yolo11s-seg`).
- Analyser des vidéos prises depuis un véhicule ou un drone.

---

## Environnement

Google Colab · GPU Tesla T4 · Python 3.13 · PyTorch [version] · Ultralytics [version] · OpenCV · scikit-image · Gradio

---

## Références

- Jocher, G. et Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
- Bolya, D. et al. (2019). *YOLACT: Real-time Instance Segmentation*. ICCV.
- Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics.
- Canny, J. (1986). *A Computational Approach to Edge Detection*. IEEE Transactions on Pattern Analysis and Machine Intelligence.

---

## Auteure

**Asma Letaief**, 3ᵉ année cycle ingénieur en informatique (FIA3-GL-AL, groupe 2).
Projet réalisé dans le cadre du module *Vision par ordinateur avancée*, année universitaire 2026–2027.

> Ce projet utilise la bibliothèque Ultralytics, distribuée sous licence AGPL-3.0.
