# Tweet Sentiment Analysis

A Naive Bayes classifier that labels tweets as positive or negative, built with NLTK on its 10,000-tweet sample.

## What I found

| Input | Test accuracy |
|---|---|
| Words and emoticons | 99.3% |
| Words only | 72.8% |

The high score is misleading. The tweets are split almost perfectly by `:)` and `:(`, so a model that sees emoticons mostly learns to look for them. With emoticons and duplicate tweets removed, the model has to rely on words such as *sad*, *miss*, *thanks*, and *awesome*, and accuracy drops to 72.8% (70.9% to 72.8% across five random splits). A coin flip would score about 50%.

## How it works

1. Drop links, handles, punctuation, and stop words.
2. Lemmatize each word using its part of speech.
3. Remove duplicate tweets so none appears in both train and test.
4. Train on 70% of the tweets and test on the other 30%.

## Run it

```sh
pip install -r requirements.txt
python sentiment_analysis.py
python sentiment_analysis.py "the show was awesome, thanks for coming"
```

The first run downloads the NLTK data.
