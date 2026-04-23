# Spam Email Detector

A Machine Learning project that classifies emails as **Spam** or **Not Spam** using Natural Language Processing.

## Features

* Text preprocessing using NLTK
* Stopword removal
* Bag-of-Words feature extraction
* Multinomial Naive Bayes classifier
* Spam probability prediction

## Dataset

Custom CSV dataset containing spam and non-spam email messages.

## How to Run

1. Install dependencies

pip install pandas scikit-learn nltk

2. Run the program

python spam_detector.py

3. Enter an email message to check if it is spam.

## Example

Input:

Congratulations! You won a free iPhone. Click here to claim.

Output:

Spam Probability: 94%
SPAM
