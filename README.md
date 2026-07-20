# Fine-tuning Mistral-7B — Style *Learn With Me*

Fine-tuning supervisé (SFT) de `Mistral-7B-Instruct` avec **LoRA** et **Unsloth** pour reproduire le style de la chaîne YouTube **Learn With Me** : vulgarisation scientifique et culturelle dynamique, format *edutainment*, avec la signature *« plus instruit, une minute à la fois »*.

## L'univers Learn With Me

Chaîne d'**edutainment** (éducation + divertissement) qui répond aux *pourquoi* et aux *comment* du quotidien. Ton rapide, visuel et direct, avec l'accroche signature **« Le saviez-vous ? »**. Quatre grands piliers :

- 🧬 **Nature & Biologie** — guépard, abeilles, pieuvre, tardigrade…
- 🏛️ **Histoire & Art** — le vol de la Joconde, la pierre de Rosette, l'imprimerie…
- 💻 **Technologie & Mystère** — l'origine du Bitcoin, le cloud, l'IA, le chiffrement…
- 🧠 **Cerveau, Psychologie & bien-être** — surcharge mentale, café qui fatigue, dopamine, sommeil…

## Aperçu

| | Avant fine-tuning | Après fine-tuning |
|---|---|---|
| Réponse | Générique, souvent en anglais, ton d'article | Script parlé, accroche *« Le saviez-vous ? »*, fait fascinant, sign-off signé Learn With Me |
| Exemple | *"Caffeine blocks adenosine receptors, which reduces the feeling of drowsiness..."* | *"Le saviez-vous ? Ton café peut te fatiguer… Abonne-toi à Learn With Me, plus instruit une minute à la fois."* |

## Structure du projet

```
.
├── fintetuning-tutorielle.ipynb    # Notebook principal (pipeline complet)
└── learn_with_me_dataset.jsonl     # Dataset : 64 paires instruction/output
```

## Dataset

`learn_with_me_dataset.jsonl` — 64 exemples au format JSONL :
- 49 **scripts de shorts** : accroche *« Le saviez-vous ? »* → un fait fascinant expliqué simplement → sign-off signature (< 1 min)
- 15 **scripts de vidéos complètes** : intro brandée → développement pédagogique avec analogies → conclusion et appel à l'action signé Learn With Me (surtout bien-être & psychologie)

Chaque `output` porte la voix de la chaîne (ton edutainment + signature *« plus instruit, une minute à la fois »*), pour que le modèle apprenne le style *et* le branding. Chaque ligne suit le schéma `{"instruction": "...", "output": "..."}`.

Pour ajuster le contenu (nouveaux sujets, autres angles), édite simplement ce JSONL : les scripts de shorts sont détectés par le mot « short » dans l'instruction, le reste est compté comme vidéos complètes.

## Pipeline

1. **Installation** — `unsloth`, `trl`, `datasets`, `torch`
2. **Chargement du dataset** — lecture JSONL + formatage template Mistral-Instruct
3. **Chargement du modèle** — `Mistral-7B-Instruct-v0.3` en quantification 4-bit (QLoRA)
4. **Configuration LoRA** — `r=16`, `alpha=32`, ~42M paramètres entraînables (0,58 % du modèle)
5. **Test avant entraînement** — baseline du modèle de base
6. **Entraînement** — 5 epochs, batch effectif 8, LR 2e-4
7. **Sauvegarde** — adaptateurs LoRA exportés dans `mistral_lwm_lora/lora/` + archive `.zip`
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

> La longueur de séquence est fixée à 768 tokens pour ne pas tronquer les scripts de vidéos complètes (les plus longs ~635 tokens).

## Prérequis

- GPU avec au moins 6 Go de VRAM (Tesla T4 ou équivalent)
- Python 3.10+
- Compatible Kaggle / Google Colab

```bash
pip install unsloth trl datasets torch
```

## Utilisation

Ouvre `fintetuning-tutorielle.ipynb` sur Kaggle ou Colab, place le fichier `learn_with_me_dataset.jsonl` dans le dossier d'entrée, puis exécute les cellules de haut en bas.

Les adaptateurs LoRA entraînés sont compatibles avec la bibliothèque [PEFT](https://github.com/huggingface/peft) de Hugging Face.
