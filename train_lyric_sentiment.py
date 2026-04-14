import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
import joblib
import nltk
from feature_engineering import add_features

nltk.download('punkt')
nltk.download('wordnet')

DATA_PATH = 'lyrics_sentiment_dataset.xlsx'
TEXT_COL = 'lyric'
LABEL_COL = 'sentiment'

# Load and split data
def load_and_split(path, text_col, label_col, test_size=0.2, random_state=42):
    df = pd.read_excel(path).dropna(subset=[text_col, label_col])
    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()
    train, test = train_test_split(df, test_size=test_size, stratify=df[label_col], random_state=random_state)
    return train, test

# Featurization
def featurise_text(train, test, text_col):
    train = add_features(train, text_col)
    test = add_features(test, text_col)
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')
    X_train = vectorizer.fit_transform(train['text_lemmatized'])
    X_test = vectorizer.transform(test['text_lemmatized'])
    extra_cols = ['text_length','num_exclam','num_question','num_upper','num_pos_words','num_neg_words']
    X_train_extra = np.array(train[extra_cols])
    X_test_extra = np.array(test[extra_cols])
    X_train_full = hstack([X_train, X_train_extra])
    X_test_full = hstack([X_test, X_test_extra])
    return X_train_full, X_test_full, vectorizer

# Training & Evaluation
def train_and_test_classifier(X_train, y_train, X_test, y_test):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    return clf, preds

if __name__ == "__main__":
    train, test = load_and_split(DATA_PATH, TEXT_COL, LABEL_COL)
    X_train, X_test, vectorizer = featurise_text(train, test, TEXT_COL)
    clf, preds = train_and_test_classifier(X_train, train[LABEL_COL], X_test, test[LABEL_COL])
    joblib.dump(clf, 'clf_sentiment.joblib')
    joblib.dump(vectorizer, 'vectorizer_sentiment.joblib')
    print('Model and vectorizer saved as clf_sentiment.joblib and vectorizer_sentiment.joblib')
