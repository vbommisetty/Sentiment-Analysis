"""Classify tweets as positive or negative with a Naive Bayes model."""

import argparse
import random
import re
import string

import nltk
from nltk import NaiveBayesClassifier, classify
from nltk.corpus import stopwords, twitter_samples
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.tag import pos_tag
from nltk.tokenize import TweetTokenizer
from nltk.tokenize.casual import EMOTICON_RE

NLTK_DATA = ["twitter_samples", "stopwords", "wordnet", "omw-1.4",
             "averaged_perceptron_tagger_eng"]
URL_OR_HANDLE = re.compile(r"https?://\S+|www\.\S+|@\w+")
WORDNET_POS = {"NN": "n", "VB": "v"}


def clean_tokens(tokens, stop_words=frozenset(), keep_emoticons=False):
    """Lemmatize tokens and drop links, handles, punctuation, and stop words."""
    lemmatizer = WordNetLemmatizer()
    cleaned = []
    for token, tag in pos_tag(tokens):
        if URL_OR_HANDLE.fullmatch(token):
            continue
        if EMOTICON_RE.fullmatch(token):
            if keep_emoticons:
                cleaned.append(token)
            continue
        word = lemmatizer.lemmatize(token, WORDNET_POS.get(tag[:2], "a")).lower()
        if word in stop_words or all(char in string.punctuation for char in word):
            continue
        cleaned.append(word)
    return cleaned


def features(tokens):
    return {token: True for token in tokens}


def load_dataset(keep_emoticons=False):
    """Return (features, label) pairs for NLTK's 10,000 labelled tweets, without duplicates."""
    stop_words = frozenset(stopwords.words("english"))
    dataset, seen = [], set()
    for label in ("positive", "negative"):
        for tokens in twitter_samples.tokenized(f"{label}_tweets.json"):
            cleaned = clean_tokens(tokens, stop_words, keep_emoticons)
            key = tuple(cleaned)
            if cleaned and key not in seen:
                seen.add(key)
                dataset.append((features(cleaned), label))
    return dataset


def evaluate(dataset, test_fraction=0.3, seed=0):
    """Train on one split and return the model with its accuracy on the other."""
    dataset = dataset[:]
    random.Random(seed).shuffle(dataset)
    n_test = int(len(dataset) * test_fraction)
    test, train = dataset[:n_test], dataset[n_test:]
    model = NaiveBayesClassifier.train(train)
    return model, classify.accuracy(model, test)


def predict(model, text):
    stop_words = frozenset(stopwords.words("english"))
    return model.classify(features(clean_tokens(TweetTokenizer().tokenize(text), stop_words)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="optional sentence to classify")
    args = parser.parse_args()

    for package in NLTK_DATA:
        nltk.download(package, quiet=True)

    _, with_emoticons = evaluate(load_dataset(keep_emoticons=True))
    model, words_only = evaluate(load_dataset())
    print(f"Test accuracy with emoticons kept:    {with_emoticons:.1%}")
    print(f"Test accuracy with emoticons removed: {words_only:.1%}")
    model.show_most_informative_features(10)

    text = " ".join(args.text) or "I ordered once, they got it wrong, never using the app again."
    print(f"\n{text!r} -> {predict(model, text)}")


if __name__ == "__main__":
    main()
