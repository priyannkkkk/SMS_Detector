# Importing essential libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

# Load dataset
df = pd.read_csv(r"C:\Users\priya\Downloads\Spam SMS Collection.txt", 
                 sep='\t', 
                 names=['label', 'message'])

# Encode labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Countplot for Spam vs Ham
plt.figure(figsize=(8,8))
sns.countplot(x='label', data=df)
plt.title('Countplot for Spam vs Ham (Imbalanced Dataset)')
plt.xlabel('Is SMS Spam?')
plt.ylabel('Count')
plt.show()

# Handle imbalance by oversampling spam
only_spam = df[df['label'] == 1]
count = int((df.shape[0] - only_spam.shape[0]) / only_spam.shape[0])
for i in range(count-1):
    df = pd.concat([df, only_spam])

# Countplot after balancing
plt.figure(figsize=(8,8))
sns.countplot(x='label', data=df)
plt.title('Countplot for Spam vs Ham (Balanced Dataset)')
plt.xlabel('Is SMS Spam?')
plt.ylabel('Count')
plt.show()

# Feature: word count
df['word_count'] = df['message'].apply(lambda x: len(x.split()))

plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
sns.histplot(df[df['label']==0].word_count, kde=True)
plt.title("Word Count Distribution (Ham)")

plt.subplot(1,2,2)
sns.histplot(df[df['label']==1].word_count, kde=True, color='red')
plt.title("Word Count Distribution (Spam)")
plt.tight_layout()
plt.show()

# Feature: contains currency symbol
def currency(x):
    for symbol in ['€', '$', '¥', '£', '₹']:
        if symbol in x:
            return 1
    return 0
df['contains_currency_symbol'] = df['message'].apply(currency)

# Feature: contains number
def numbers(x):
    return 1 if any(ch.isdigit() for ch in x) else 0
df['contains_number'] = df['message'].apply(numbers)

plt.figure(figsize=(8,8))
sns.countplot(x='contains_number', data=df, hue='label')
plt.title('Does SMS Contain Numbers?')
plt.xlabel('Contains Number')
plt.ylabel('Count')
plt.legend(labels=['Ham','Spam'])
plt.show()

# NLP Preprocessing
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

wnl = WordNetLemmatizer()
corpus = []

for sms in list(df['message']):
    msg = re.sub('[^a-zA-Z]', ' ', sms)
    msg = msg.lower()
    words = msg.split()
    words = [word for word in words if word not in set(stopwords.words('english'))]
    words = [wnl.lemmatize(word) for word in words]
    corpus.append(' '.join(words))

# TF-IDF Features
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features=500)
X = pd.DataFrame(tfidf.fit_transform(corpus).toarray(),
                 columns=tfidf.get_feature_names_out())
y = df['label']

# Train-Test Split
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Models
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

# Naive Bayes
mnb = MultinomialNB()
cv = cross_val_score(mnb, X, y, scoring='f1', cv=10)
print("Naive Bayes Avg F1:", round(cv.mean(),3))
mnb.fit(X_train, y_train)
print(classification_report(y_test, mnb.predict(X_test)))

# Decision Tree
dt = DecisionTreeClassifier()
cv = cross_val_score(dt, X, y, scoring='f1', cv=10)
print("Decision Tree Avg F1:", round(cv.mean(),3))
dt.fit(X_train, y_train)
print(classification_report(y_test, dt.predict(X_test)))

# Random Forest
rf = RandomForestClassifier(n_estimators=50, random_state=42)
cv = cross_val_score(rf, X, y, scoring='f1', cv=10)
print("Random Forest Avg F1:", round(cv.mean(),3))
rf.fit(X_train, y_train)
print(classification_report(y_test, rf.predict(X_test)))

# Voting Classifier
vc = VotingClassifier([('dt', DecisionTreeClassifier()),
                       ('nb', MultinomialNB())],
                       weights=[2,1], voting='hard')
cv = cross_val_score(vc, X, y, scoring='f1', cv=10)
print("VotingClassifier Avg F1:", round(cv.mean(),3))

# Prediction function
def predict_spam(sample_message):
    msg = re.sub('[^a-zA-Z]', ' ', sample_message).lower()
    words = msg.split()
    words = [word for word in words if word not in set(stopwords.words('english'))]
    words = [wnl.lemmatize(word) for word in words]
    final_msg = ' '.join(words)
    temp = tfidf.transform([final_msg]).toarray()
    temp_df = pd.DataFrame(temp, columns=tfidf.get_feature_names_out())  # ✅ Fix warning
    return int(rf.predict(temp_df)[0])

# Test Predictions
samples = [
    "IMPORTANT - You could be entitled up to £3,160 in compensation...",
    "Came to think of it. I have never got a spam message before.",
    "Sam, your rent payment for Jan 19 has been received. $1,300...",
    "Tammy, thanks for choosing Carl’s Car Wash for your express polish."
]

for s in samples:
    print(s, "=>", "SPAM" if predict_spam(s) else "HAM")