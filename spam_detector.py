import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

nltk.download('stopwords')

df = pd.read_csv("spam_emails.csv")

df["text"] = df["text"].apply(lambda x: x.replace("\r\n"," ").replace("Subject:",""))
stemmer = PorterStemmer()
stopwords_set = set(stopwords.words("english"))

corpus = []
for text in df["text"]:
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()

    words = [stemmer.stem(word) for word in words if word not in stopwords_set]
    text = " ".join(words)

    corpus.append(text)

vectorizer = CountVectorizer(max_features=5000)
X = vectorizer.fit_transform(corpus).toarray()
y = df["spam"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf = RandomForestClassifier(n_jobs=-1)
clf.fit(X_train, y_train)

accuracy = clf.score(X_test, y_test)
print("Model Accuracy:", accuracy)


email_to_classify = input("Enter an email message: ")

email_text = email_to_classify.lower()
email_text = email_text.translate(str.maketrans('', '', string.punctuation))
words = email_text.split()

words = [stemmer.stem(word) for word in words if word not in stopwords_set]

email_corpus = [" ".join(words)]

X_email = vectorizer.transform(email_corpus)

prediction = clf.predict(X_email)

if prediction[0] == 1:
    print("SPAM EMAIL")
else:
    print("NOT SPAM ")    