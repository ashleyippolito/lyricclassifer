import joblib
import numpy as np
from feature_engineering import add_features
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import pandas as pd

# Load model and vectorizer
clf = joblib.load('clf_sentiment.joblib')
vectorizer = joblib.load('vectorizer_sentiment.joblib')
EXTRA_COLS = ['text_length','num_exclam','num_question','num_upper','num_pos_words','num_neg_words']

def classify_lyric_sentiment(lyric: str):
    df = pd.DataFrame({"lyric": [lyric]})
    df = add_features(df, "lyric")
    X_text = vectorizer.transform(df['text_lemmatized'])
    X_extra = np.array(df[EXTRA_COLS])
    X_full = hstack([X_text, X_extra])
    pred = clf.predict(X_full)[0]
    return pred
