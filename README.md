# Sentiment Analysis using Machine Learning

## Project Description

A sentiment analysis app that classifies text as Positive, Neutral, or Negative using machine learning. The model is trained on a Twitter dataset (about 27,000 tweets) and deployed with Streamlit.

## Live Demo
Try it here: https://sentimentanalysis-oqwjmfc7apbtmguhigpegf.streamlit.app/

## Project Structure
├── sentiment_app.py # Streamlit app
├── preprocessing.py # text cleaning, shared by notebook and app
├── sentiment_pipeline.pkl # trained pipeline (cleaning + TF-IDF + model)
├── Sentiment_Analysis.ipynb # training and experiments
├── requirements.txt
└── Tweets.csv # dataset



## App Screenshots

| Positive | Neutral | Negative |
|---|---|---|
| ![Positive](app_screenshot_positive_prediction.png) | ![Neutral](app_screenshot_neutral_prediction.png) | ![Negative](app_screenshot_negative_prediction.png) |

## Evaluation Plots

![Confusion matrix](confusion_matrix_SA.png)
![Model comparison](model_comparison.png)

## Dataset

* Tweets.csv, a Twitter sentiment dataset
* Labels: Positive, Neutral, Negative
* Mild class imbalance (Neutral is the largest class)

## Text Preprocessing

* Lowercasing
* Removing URLs and special characters
* Splitting text into words (whitespace splitting)
* Stopword removal (negation words such as "not" are kept)
* Lemmatization
* TF-IDF vectorization with unigrams and bigrams

## Models Compared

| Model | Test Accuracy |
|---|---|
| Logistic Regression | 69.14% |
| SVM (LinearSVC) | 67.87% |
| Naive Bayes | 64.30% |

Logistic Regression performed best and was selected for tuning.

## Final Model (Pipeline + Hyperparameter Tuning)

The final model is a single scikit-learn Pipeline (cleaning, TF-IDF, Logistic Regression) fit on the training split only, so preprocessing at training and prediction time cannot drift apart and no test data leaks into training.

Hyperparameters were tuned with GridSearchCV (3-fold CV, macro-F1), searching C, max_features, n-gram range, and class weights, followed by a narrower second search. Best settings: C=0.5, class_weight='balanced', unigrams + bigrams.

| | Baseline | Tuned |
|---|---|---|
| Accuracy | 69.0% | 69.2% |
| Macro-F1 | 0.69 | 0.70 |
| Negative recall | 0.62 | 0.70 |

Accuracy changed little, but class balance improved: the tuned model catches many more negative tweets. This suggests the model is limited by its features (TF-IDF cannot capture sarcasm or deeper context), not by its settings.

5-fold cross-validation on the earlier pipeline gave a stable macro-F1 of 0.694 (+/- 0.001).

## Known Issues & Fixes

### Negation handling bug (fixed)

"The movie was not bad" was classified as Negative because NLTK's default stopword list contains "not", so the cleaning step turned it into "movie bad". Fix: negation words were excluded from stopword removal and bigrams were added to TF-IDF.

### Lemmatizer bug (fixed)

The lemmatizer turned "boss" into "bos". Words ending in "ss" are now skipped.

### Evaluation leakage (fixed)

An early comparison evaluated a model on rows it had been trained on, which inflated the score. The final model is evaluated only on a held-out test set.

### Remaining limitation

Negation marking joins a negation with the next word ("not bad" becomes "not_bad"), which fixed "not bad" being predicted as Negative at no cost in accuracy. In the training data "not bad" is mostly labeled Positive (6 of 11 tweets). The app shows a confidence score and a low-confidence warning for such inputs.

## Pre-trained Transformer Experiment

A pre-trained DistilBERT sentiment model was tested for reference. It only has Positive and Negative classes (no Neutral), so it is not a fair comparison with this 3-class model.

## Limitations & Future Improvements

* Fine-tuning a tweet-trained transformer would likely improve accuracy.
* Lemmatization could use part-of-speech tags for better accuracy.
* Emojis and punctuation (such as "!!!") are currently removed but carry sentiment in tweets.

## How to Run

1. Install the libraries: `pip install -r requirements.txt`
2. Open the project folder in a terminal.
3. Run: `streamlit run sentiment_app.py`
4. Open the local URL shown in the browser.
5. Enter text and click **Predict Sentiment**.
