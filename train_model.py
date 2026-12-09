
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# 2. Select required columns
data = data.iloc[:, :2]
data.columns = ["label", "message"]

# 3. Clean dataset
data = data.dropna()
data["label"] = data["label"].str.lower().str.strip()
data = data[data["label"].isin(["spam", "ham"])]

# 4. Convert labels into numbers
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

# 5. Separate input and output
X = data["message"]
y = data["label"]

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 8. Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 9. Test model
predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"],
    zero_division=0
))

# 10. Save model and vectorizer
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/spam_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model and vectorizer saved successfully!")
