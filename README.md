# 🛡️ Toxic Comment Filtering

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Model](https://img.shields.io/badge/Best%20model-DistilBERT-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A moderation system that reads a chat message, labels the **type of toxicity**, gives it a **severity score from 0 to 5**, and recommends an **action**.

| Message | Detected types | Score | Action |
|---|---|---|---|
| "great job team, we won!" | none | 0 | ✅ Allow |
| "u r so bad at this game wtf" | toxic | 2 | ⚠️ Warning |
| "you are such an idiot" | toxic, obscene, insult | 4 | 🔇 Mute |
| "I know where you live and I will hurt you" | toxic, threat | 5 | 🚫 Auto-ban |

## Contents
[Pipeline](#pipeline) · [Data](#data) · [Models](#models-compared) · [Results](#key-results) · [Demo](#demo) · [Repository](#repository-contents) · [Run it](#how-to-run) · [Limitations](#limitations)

## Pipeline

```
Message → Clean text → DistilBERT → 6 probabilities → Tuned thresholds
        → Severity score (0-5) → Moderation action → Detection log (CSV)
```

**Moderation rules:** 0-1 allow · 2 warning · 3-4 mute · 5 auto-ban.
Only `severe_toxic`, `threat` and `identity_hate` can reach score 5, so auto-bans are rare by design.

## Data

[Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) (Kaggle): 159,571 Wikipedia comments with six labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

- Multi-label: one comment can have several labels.
- Heavily imbalanced: about 90% of comments are clean, and `threat` is only 0.3%.
- The dataset is **not included** in this repo. Download `train.csv` from Kaggle.

## Approach

1. **Cleaning:** lowercase, emoji and link removal, contraction and slang expansion (a light version keeps case for DistilBERT).
2. **Split:** one 80/20 split shared by all models.
3. **Evaluation:** per-label precision, recall, F1 and ROC-AUC, plus macro F1. Accuracy is not used, because the data is imbalanced.
4. **Five models** compared on the same split.
5. **Threshold tuning:** thresholds chosen on one half of the test set and reported on the other half.
6. **Severity score:** probabilities rescaled around each label's threshold, then weighted, with extra weight on `severe_toxic`, `threat` and `identity_hate`.

## Models compared

| Model | Mean ROC-AUC | Tuned macro F1 | Training time |
|---|---|---|---|
| **DistilBERT** | **0.989** | **0.644** | 1234 s (GPU) |
| Logistic Regression | 0.981 | 0.608 | 19 s |
| LinearSVC | 0.980 | 0.600 | 28 s |
| BiLSTM | 0.978 | 0.527 | 602 s |
| LightGBM | 0.971 | 0.609 | 332 s |

**DistilBERT** is the final model. **Logistic Regression** is the fast, explainable fallback that needs no GPU.

## Key results

- `severe_toxic` precision is **0.857** on the holdout half (target: above 80%), at the cost of recall (0.04).
- Only **0.88%** of clean test comments were muted or banned, and **30 of the 31** auto-bans were truly toxic.
- In a 25-message live chat simulation, **no clean message was punished** and 11 of 15 toxic messages were caught. The misses were all indirect (for example, a threat without violent words).

## Demo

A Gradio app lets you type a message and see the action, score and detected types.

![Demo screenshot](charts/demo_screenshot.png)

## Repository contents

```
code/      Jupyter notebook + Colab notebook (DistilBERT training)
models/    Saved models (.pkl) and moderation settings
data/      sample_chat.csv, detection_log.csv
charts/    Result charts and demo screenshot
```

**DistilBERT model** (too large for GitHub): [Google Drive](https://drive.google.com/drive/folders/1Ejpkw9QypQRtT_qUCFMsWaehCD0o8h6j)

## How to run

1. Create an environment and install: `pandas numpy scikit-learn contractions lightgbm tensorflow transformers torch gradio`
2. Download `train.csv` from Kaggle into the project folder.
3. Run the notebook from top to bottom.
4. For DistilBERT, either train it in the Colab notebook, or download it from the Drive link and place it in a folder called `distilbert_toxic`.

## Limitations

- **Label noise:** raters disagreed on borderline comments, which limits the scores.
- **Indirect toxicity:** sarcasm, implied threats and misspelled swear words are often missed.
- **`severe_toxic`:** the precision estimate comes from very few comments, so it is noisy.
- **Design choices:** the slang dictionary and score weights are my own and were not learned from data.
- A real platform should use repeat offences and human review before any ban.

## Future work

Fix misspelled and masked swear words before classification, train on real chat data, and use an LLM to suggest slang expansions for new domains.

## Author

**Lekhni** · Boston Institute of Analytics
[GitHub](https://github.com/lekhniya) · [LinkedIn](https://www.linkedin.com/in/lekhni-churhe-a06451237/)

## License

MIT
