# Song Lyric Sentiment Classifier

This project builds a sentiment classifier for song lyrics using a custom dataset derived from Dylan Scott's discography and sample data. The classifier predicts the sentiment (emotion) of a lyric line.

## Features
- Reads and processes Excel (.xlsx) data (`lyrics_sentiment_dataset.xlsx`)
- Advanced text preprocessing: cleaning, lemmatization, n-grams
- Custom feature engineering: text length, punctuation, uppercase words, sentiment lexicon counts
- Model training and evaluation (Logistic Regression)
- Flask web app for user lyric sentiment prediction

## Main Scripts
- `train_lyric_sentiment.py`: Trains and evaluates the lyric sentiment classifier
- `feature_engineering.py`: Feature engineering and featurization logic
- `classify_lyric_sentiment.py`: Loads the trained model for inference
- `app.py`: Flask web app for user interface

## Usage
```bash
# Install dependencies
pip install -r requirements.txt

# Prepare NLTK data (first time only)
python download_nltk_data.py

# Create the lyric sentiment dataset (first time only)
python create_lyrics_sentiment_dataset.py

# Train the classifier
python train_lyric_sentiment.py

# Run the web app
python app.py
```

## Data
- The main dataset is `lyrics_sentiment_dataset.xlsx` (columns: `lyric`, `sentiment`).
- The classifier predicts the sentiment label for a given lyric.

## Results
- The classifier achieves ~69% accuracy on the test set (see report.txt for details).

---

For more details, see the included report.txt.
