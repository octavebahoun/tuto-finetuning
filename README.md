# Fine-tuning Mistral-7B — Style créateur de contenu éducatif

Fine-tuning supervisé (SFT) de `Mistral-7B-Instruct` avec **LoRA** et **Unsloth** pour reproduire le style d'un créateur de vulgarisation YouTube (scripts de shorts et de vidéos complètes).

## Aperçu

| | Avant fine-tuning | Après fine-tuning |
|---|---|---|
| Réponse | Générique, souvent en anglais, structure d'article | Script parlé, en français, avec hook + explication pédagogique + appel à l'action |
| Exemple | *"The sky appears blue due to Rayleigh scattering of sunlight..."* | *"Stop, regarde le ciel deux secondes. Il est bleu, mais la lumière du Soleil, elle, est blanche. Alors d'où vient cette couleur ?… Abonne-toi."* |

## Structure du projet

```
.
├── fintetuning-tutorielle.ipynb    # Notebook principal (pipeline complet)
└── vulgarisation_dataset.jsonl     # Dataset : 87 paires instruction/output
```

## Dataset

`vulgarisation_dataset.jsonl` — 87 exemples au format JSONL :
- 57 **scripts de shorts** : hook rapide, un fait expliqué simplement, mini-chute et appel à l'action
- 30 **scripts de vidéos complètes** : introduction, développement pédagogique avec analogies, conclusion et call-to-action

Les sujets couvrent la vulgarisation générale : sciences, corps humain, espace, histoire, technologie, économie, psychologie… Chaque ligne suit le schéma `{"instruction": "...", "output": "..."}`.

Pour adapter le dataset à un autre créateur ou d'autres sujets, il suffit d'éditer ce fichier JSONL (les scripts de shorts sont détectés par le mot « short » dans l'instruction, le reste est compté comme vidéos complètes).

## Pipeline

1. **Installation** — `unsloth`, `trl`, `datasets`, `torch`
2. **Chargement du dataset** — lecture JSONL + formatage template Mistral-Instruct
3. **Chargement du modèle** — `Mistral-7B-Instruct-v0.3` en quantification 4-bit (QLoRA)
4. **Configuration LoRA** — `r=16`, `alpha=32`, ~42M paramètres entraînables (0,58 % du modèle)
5. **Test avant entraînement** — baseline du modèle de base
6. **Entraînement** — 5 epochs, batch effectif 8, LR 2e-4
7. **Sauvegarde** — adaptateurs LoRA exportés dans `mistral_edu_lora/lora/` + archive `.zip`
8. **Comparaison avant/après** — validation qualitative

## Hyperparamètres

| Paramètre | Valeur |
|---|---|
| Modèle de base | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` |
| Longueur max séquence | 768 tokens |
| LoRA r / alpha | 16 / 32 |
| Epochs | 5 |
| Batch size effectif | 8 (2 × 4 gradient accumulation) |
| Learning rate | 2e-4 |

> La longueur de séquence est passée à 768 tokens pour ne pas tronquer les scripts de vidéos complètes, plus longs que les shorts.

## Prérequis

- GPU avec au moins 6 Go de VRAM (Tesla T4 ou équivalent)
- Python 3.10+
- Compatible Kaggle / Google Colab

```bash
pip install unsloth trl datasets torch
```

## Utilisation

Ouvre `fintetuning-tutorielle.ipynb` sur Kaggle ou Colab, place le fichier `vulgarisation_dataset.jsonl` dans le dossier d'entrée, puis exécute les cellules de haut en bas.

Les adaptateurs LoRA entraînés sont compatibles avec la bibliothèque [PEFT](https://github.com/huggingface/peft) de Hugging Face.
