# Fine-tuning Mistral-7B — Style Tibo InShape

Fine-tuning supervisé (SFT) de `Mistral-7B-Instruct` avec **LoRA** et **Unsloth** pour reproduire le style d'écriture YouTube de Tibo InShape (intros et outros).

## Aperçu

| | Avant fine-tuning | Après fine-tuning |
|---|---|---|
| Réponse | Générique, en anglais, avec emojis | Naturelle, en français, dans le style Tibo |
| Exemple | *"Get ready to fire up your engines, fitness fam!"* | *"ça a tout donné dans la team shape cette vidéo c'était une vraie fierté collective… Boooom"* |

## Structure du projet

```
.
├── fintetuning-tutorielle.ipynb   # Notebook principal (pipeline complet)
└── tibo_inshape_dataset.jsonl     # Dataset : 100 paires instruction/output
```

## Dataset

`tibo_inshape_dataset.jsonl` — 100 exemples au format JSONL :
- 50 **intros** YouTube dans le style Tibo InShape
- 50 **outros** YouTube dans le style Tibo InShape

Chaque ligne suit le schéma `{"instruction": "...", "output": "..."}`.

## Pipeline

1. **Installation** — `unsloth`, `trl`, `datasets`, `torch`
2. **Chargement du dataset** — lecture JSONL + formatage template Mistral-Instruct
3. **Chargement du modèle** — `Mistral-7B-Instruct-v0.3` en quantification 4-bit (QLoRA, ~6 Go VRAM)
4. **Configuration LoRA** — `r=16`, `alpha=32`, ~42M paramètres entraînables (0,58 % du modèle)
5. **Test avant entraînement** — baseline du modèle de base
6. **Entraînement** — 5 epochs, batch effectif 8, LR 2e-4, durée ~264 s sur Tesla T4
7. **Sauvegarde** — adaptateurs LoRA exportés dans `mistral_tibo_lora/lora/` + archive `.zip`
8. **Comparaison avant/après** — validation qualitative

## Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Modèle de base | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` |
| Longueur max séquence | 512 tokens |
| LoRA r / alpha | 16 / 32 |
| Epochs | 5 |
| Batch size effectif | 8 (2 × 4 gradient accumulation) |
| Learning rate | 2e-4 |
| Loss finale | 0.9206 |

## Prérequis

- GPU avec au moins 6 Go de VRAM (Tesla T4 ou équivalent)
- Python 3.10+
- Compatible Kaggle / Google Colab

```bash
pip install unsloth trl datasets torch
```

## Utilisation

Ouvre `fintetuning-tutorielle.ipynb` sur Kaggle ou Colab, place le fichier `tibo_inshape_dataset.jsonl` dans le dossier d'entrée, puis exécute les cellules de haut en bas.

Les adaptateurs LoRA entraînés sont compatibles avec la bibliothèque [PEFT](https://github.com/huggingface/peft) de Hugging Face.
