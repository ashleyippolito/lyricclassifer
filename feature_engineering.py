import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize
import nltk
nltk.download('punkt')
nltk.download('wordnet')

POS_WORDS = set(['good','great','excellent','amazing','wonderful','love','best','awesome','fantastic','enjoyed','positive','favorite','liked','perfect','fun'])
NEG_WORDS = set(['bad','worst','awful','boring','terrible','hate','poor','disappointing','negative','waste','dull','dislike','horrible','annoying','predictable'])

def lemmatize_text(text):
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(str(text).lower())
    return ' '.join([lemmatizer.lemmatize(token) for token in tokens])

def add_features(df, text_col):
    df = df.copy()
    df['text_lemmatized'] = df[text_col].apply(lemmatize_text)
    df['text_length'] = df[text_col].apply(lambda x: len(str(x)))
    df['num_exclam'] = df[text_col].apply(lambda x: str(x).count('!'))
    df['num_question'] = df[text_col].apply(lambda x: str(x).count('?'))
    df['num_upper'] = df[text_col].apply(lambda x: sum(1 for w in str(x).split() if w.isupper() and len(w) > 1))
    df['num_pos_words'] = df[text_col].apply(lambda x: sum(1 for w in word_tokenize(str(x).lower()) if w in POS_WORDS))
    df['num_neg_words'] = df[text_col].apply(lambda x: sum(1 for w in word_tokenize(str(x).lower()) if w in NEG_WORDS))
    return df
