# 📰 Fake News Detector: An AI Decision-Support Tool for Misinformation Risk

**MBA Capstone Project · Artificial Intelligence & Business Analytics**

**Submitted by:** N.R. Sanjana · Reg. No. 122501025 · Saveetha School of Management

🔗 Repo: https://github.com/sannrajen-ops/fake-news-detector

🚀 **Live demo:** https://sannrajen-ops.github.io/fake-news-detector/ (runs in any browser, phone included, with no install)

A working machine-learning model that reads a news headline or article and estimates whether it is **real or fake**. It also explains *which words* drove the decision. It ships with a web app and a JSON API, so a newsroom, a brand-safety team or a fact-checking desk could plug it into its workflow.

![Model comparison](reports/figures/model_comparison.png)

---

## 1. Business problem

Misinformation costs money and trust. Brands lose value when their ads appear next to false stories. Platforms face regulatory pressure, for example India's IT Rules, 2021. Fact-checkers cannot read everything by hand.

**Goal:** triage incoming content automatically so human reviewers spend their time on the riskiest items.

| Stakeholder | Value delivered |
|---|---|
| Fact-checking teams | Rank thousands of items per hour by risk score |
| Brand-safety / ad-tech | Block ad placement next to likely-fake content |
| Social platforms | Add friction ("verify before sharing") to high-risk posts |
| Readers | A quick, explainable second opinion |

## 2. How it works

```
News text ──► Cleaning ──► TF-IDF features ──► Logistic Regression ──► REAL / FAKE + confidence + reasons
            (lowercase,     (words & 2-word      (trained on labelled
             strip URLs)     phrases)             articles)
```

* **Text cleaning:** lowercase the text, remove URLs and punctuation, and keep `!` (sensational punctuation is a signal).
* **Features:** TF-IDF on single words and word pairs, with English stop-words removed.
* **Models compared:** Logistic Regression, Naive Bayes, Linear SVM and Passive-Aggressive, using 5-fold cross-validation.
* **Deployed model:** Logistic Regression. It scored as well as the best model, it gives calibrated probabilities, and every prediction can be **explained word by word**. Managers and regulators need that explainability.

## 3. Results (sample dataset)

| Metric (held-out test set, 480 articles) | Score |
|---|---|
| Accuracy | **95.4 %** |
| Precision (FAKE) | 96.2 % |
| Recall (FAKE) | 94.6 % |
| F1 (FAKE) | 95.4 % |

<p float="left">
  <img src="reports/figures/confusion_matrix.png" width="45%">
  <img src="reports/figures/top_words.png" width="50%">
</p>

> ⚠️ **About the data.** The repo includes `data/sample_news.csv`, a **synthetic** dataset of 2,400 articles. It lets the project run anywhere with no download. It contains deliberate "hard cases" and 6 % label noise, so the scores are realistic rather than a perfect 100 %. For your final submission, retrain on a real public dataset (see Section 5). All numbers in `reports/` update automatically when you retrain.

## 4. Run it yourself

```bash
git clone https://github.com/sannrajen-ops/fake-news-detector.git
cd fake-news-detector
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py          # trains models, saves model + charts + metrics
python app/app.py            # open http://127.0.0.1:5000
```

Other ways to use it:

```bash
python src/predict.py "Banks will freeze all accounts tomorrow, forward to everyone!!!"
# Prediction: FAKE  (confidence 83%)

curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "RBI said on Friday that inflation eased to 4.5 percent."}'

pytest -q                    # 6 automated tests
```

### Live web demo (GitHub Pages)

`docs/index.html` is a self-contained web page that runs the **same trained model** in the browser. Its predictions match the Python model on all 303 test texts checked. Rebuild it after retraining:

```bash
python src/train.py && python web/build.py
```

To host it for free: repo **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `docs` → Save**.

## 5. Using a real dataset (recommended for final results)

1. Download a labelled dataset. Good options:
   * **WELFake** (72k articles) on Kaggle. Its `label` column uses 1 = fake.
   * **ISOT Fake News** (University of Victoria). Combine `True.csv` and `Fake.csv` and add a `label` column.
   * **IFND – Indian Fake News Dataset** on Kaggle, for an India-specific angle.
2. Save it in `data/`. It needs a `label` column plus `title` and/or `text` columns.
3. Retrain:
   ```bash
   python src/train.py --data data/WELFake_Dataset.csv            # label 1 = fake
   python src/train.py --data data/my.csv --label-one-is real     # if 1 = real
   ```

## 6. Project structure

```
fake-news-detector/
├── app/                  Flask web app + HTML template
├── docs/                 live browser demo (GitHub Pages)
├── web/                  builds the browser demo from the trained model
├── data/                 sample dataset + generator script
├── models/               trained model (fake_news_model.joblib)
├── reports/              metrics.json + figures/
├── src/
│   ├── preprocess.py     cleaning + loading
│   ├── train.py          model comparison, training, evaluation
│   └── predict.py        prediction + word-level explanation
├── tests/                pytest tests
└── requirements.txt
```

## 7. Limitations & ethics

* The model judges **writing style, not truth**. A calmly written lie can pass, and a dramatic true headline can be flagged. Use it to triage, never as a final verdict.
* It can learn **entity bias**, for example linking an organisation's name with fake stories because of how the data was collected. Audit the top-words chart after each retrain.
* News language drifts, so retrain regularly on fresh data.
* Keep a human in the loop for takedown decisions. False positives suppress legitimate speech.

## 8. Future scope

* Transformer models (e.g. DistilBERT, IndicBERT) for higher accuracy and Indian languages
* Source-credibility and fact-database features
* Deploy on Render or Hugging Face Spaces, and add a browser extension

## License

MIT. Free to use for learning.
