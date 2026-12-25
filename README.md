# Amazon Product Review Sentiment Analysis

Classifies product review text into positive, neutral, or negative sentiment using NLP, TF-IDF and Logistic Regression.

**Dataset transparency:** The included 120-row CSV is generated sample data for learning. It is not scraped from Amazon and is not actual customer feedback.

## Features
- Load and inspect reviews
- Clean and normalize text
- TF-IDF text feature extraction
- Multi-class Logistic Regression
- Accuracy, precision, recall and F1 evaluation
- Sentiment distribution and confusion-matrix charts
- Save trained model

## Tools
Python, Pandas, scikit-learn, TF-IDF, Logistic Regression, Matplotlib, Joblib.

## Run
```bash
pip install -r requirements.txt
python sentiment_analysis.py
```
Results are saved in `outputs/`.

For real-world claims, replace the sample data with a larger, representative and properly licensed dataset. The sample accuracy is only a demonstration, not evidence of Amazon-wide performance.
