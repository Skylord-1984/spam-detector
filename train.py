import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from preprocess import clean

# Phase 1: Dataset + preprocessing
df = pd.read_csv("spam.csv")[["Category", "Message"]]
df.columns = ["label", "message"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})
df = df.dropna().drop_duplicates()
df["clean"] = df["message"].apply(clean)

print("Dataset size:", len(df))
print(df["label"].value_counts(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# TF-IDF + Naive Bayes
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)),
    ("nb", MultinomialNB()),
])
model.fit(X_train, y_train)

# Phase 2: Evaluation
y_pred = model.predict(X_test)
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1-Score :", round(f1_score(y_test, y_pred), 4))
print("\nConfusion Matrix (rows=actual, cols=predicted):")
print("          ham  spam")
print(confusion_matrix(y_test, y_pred))
print("\n", classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# Phase 3 (part 1): Save model
joblib.dump(model, "spam_model.joblib")
print("Model saved to spam_model.joblib")