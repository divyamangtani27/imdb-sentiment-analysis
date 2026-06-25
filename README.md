# 🎬 IMDB Sentiment Analysis

A Natural Language Processing (NLP) project that classifies movie reviews from the IMDB dataset as positive or negative using machine learning. Covers the complete ML pipeline — from raw text preprocessing to model evaluation and live prediction.

## 📌 Project Overview

This project performs sentiment analysis on 50,000 IMDB movie reviews. It explores the data visually, cleans raw text using NLP techniques, converts it into numerical features using TF-IDF, and trains two classification models — Logistic Regression and Random Forest — comparing their performance.

## 📂 Dataset

- Source: [IMDB Dataset of 50K Movie Reviews – Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Size: 50,000 reviews
- Classes: Positive / Negative (balanced — 25,000 each)
- Features: Raw review text + sentiment label

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Environment | Google Colab |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, WordCloud |
| NLP | NLTK (tokenization, stopwords, lemmatization), BeautifulSoup |
| Feature Engineering | TF-IDF Vectorizer (top 5000 features) |
| Modeling | Scikit-learn (Logistic Regression, Random Forest) |
| Evaluation | Accuracy, Classification Report, Confusion Matrix, ROC-AUC |

## 🔄 Project Pipeline

- **EDA** — Class balance check, missing value check, sentiment distribution
- **Text Preprocessing** — HTML removal, lowercasing, punctuation removal, tokenization, stopword removal, lemmatization
- **Text EDA** — Word clouds and top 20 words before and after cleaning
- **Feature Engineering** — TF-IDF Vectorization (5000 features), Label Encoding, 80/20 split
- **Modeling** — Logistic Regression and Random Forest


## 📊 Results

| Model | Accuracy | AUC Score |
|---|---|---|
| Logistic Regression | 88.56% | 0.9563 |
| Random Forest | 84.60% | 0.9268 |

Winner: Logistic Regression — faster to train and achieved higher accuracy on this text classification task.

## 🔮 Live Prediction

A custom predict_sentiment() function was built using the trained Logistic Regression model:

```python
predict_sentiment("This movie was absolutely brilliant, I loved every second of it!")
# → Sentiment: POSITIVE 😊 | Confidence: 95.97%

predict_sentiment("Terrible movie, complete waste of time. I want my money back.")
# → Sentiment: NEGATIVE 😞 | Confidence: 99.95%
```

## 📁 File Structure
## 🚀 How to Run

1. Open Sentiment_Analysis.ipynb in Google Colab or Jupyter Notebook
2. Upload IMDB Dataset.csv when prompted
3. Run all cells in order

## 👩‍💻 Author

Divya Mangtani
B.Tech AI & ML | Symbiosis Institute of Technology, Pune (2025–2029)
