# Airline Customer Sentiment Analysis (NLP)

What do customers say about US airlines on Twitter, what do they complain about, and can a model triage their tweets automatically?

**Dataset:** [Twitter US Airline Sentiment — Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (14,640 tweets, 6 airlines, February 2015).

## Results

| Task | Model | Test result |
|---|---|---|
| Sentiment (negative / neutral / positive) | **Twitter-RoBERTa, fine-tuned (transformer)** | Macro F1 **0.813**, accuracy 85.4% |
| Sentiment, classic model | TF-IDF (word + char n-grams) + Linear SVM | Macro F1 0.773, accuracy 82.6% |
| Same, tweets where all annotators agreed | Twitter-RoBERTa fine-tuned / Linear SVM | Accuracy **94.0%** / 90.4% |
| Other transformers (same test set) | DistilBERT fine-tuned / Twitter-RoBERTa ready-made | Macro F1 0.782 / 0.726 |
| Off-the-shelf baseline | VADER lexicon | Macro F1 0.445 |
| Complaint reason (9 classes) | TF-IDF + Logistic Regression | Accuracy 66.6% (vs 36.5% majority), macro F1 0.60 |

## Key findings

- 62.7% of tweets are negative; US Airways (78%), American (72%) and United (69%) get the most negative tweets, Virgin America the fewest (36%).
- Customer service is the #1 complaint (31.7%) and leads for 5 of 6 airlines; JetBlue's #1 is late flights.
- Three hidden data problems were found and handled:
  - tweets labeled "Delta" are addressed to @JetBlue (99.8%) → relabeled;
  - a find-and-replace damaged the text ("cancel" → "Cancelled Flight" in 1,020 tweets, "late" → "Late Flight" in 451) → reversed;
  - American Airlines tweets were only collected from 22 Feb → flagged as a limitation.

## Workflow

1. Data-quality audit and cleaning
2. Exploratory analysis (sentiment by airline, complaint mix, distinctive words)
3. Text preprocessing (URLs, mentions, emoticons, negations; stop words kept on purpose)
4. TF-IDF features: word 1-2 grams + character 2-5 grams
5. Models: majority baseline, VADER, Complement Naive Bayes, Logistic Regression, Linear SVM
6. 5-fold CV + GridSearchCV on macro F1, held-out test set
7. Error analysis and label-confidence check
8. Complaint-routing classifier and business recommendations

## Tools

Python · Jupyter · pandas · NumPy · re · Matplotlib · Seaborn · scikit-learn · vaderSentiment · PyTorch · Hugging Face Transformers

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Airline_Sentiment_NLP.ipynb
```

The notebook expects `data/Tweets.csv`, writes charts to `figures/`, and exports the exact train/test split to `data/model_split.csv`.

## Part 2: transformer comparison (GPU)

`Transformer_Comparison.ipynb` tests modern transformer models on the same train and test tweets:
Twitter-RoBERTa used ready-made, DistilBERT fine-tuned, and Twitter-RoBERTa fine-tuned.
Open it and Run All on a machine with an NVIDIA GPU; its first cell installs a CUDA build of PyTorch
(CUDA 12.8 or newer, needed for RTX 50-series cards) and Hugging Face `transformers` if they are missing.
It saves `transformer_results.json` and `data/transformer_predictions.csv`.

Results on an NVIDIA RTX 5070 laptop GPU (PyTorch 2.11, CUDA 12.8): the fine-tuned Twitter-RoBERTa reached
**0.813 macro F1** vs 0.773 for the Linear SVM, fixed 235 of the SVM's 496 test errors (making 154 new ones),
and got all three "hard" tweets from the error analysis right. Fine-tuning took 2.2 minutes.

## Author

Waseem Mahmoud — [GitHub](https://github.com/waseemalali)
