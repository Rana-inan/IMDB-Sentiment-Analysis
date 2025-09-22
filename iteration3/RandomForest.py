import re
import os
import pickle
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, average_precision_score
from sklearn.model_selection import train_test_split

# File paths
model_and_vectorizer_path = "RandomForest.pkl"
data_path = "cleaned_data.json"

# Function to handle negations
def handle_negations(text):
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)
    text = re.sub(r"\bno\s+(\w+)", r"no_\1", text)
    return text

# Save both the model and vectorizer to a single file using pickle
def save_model_and_vectorizer(tfidf, model, filepath):
    with open(filepath, "wb") as file:
        pickle.dump({"tfidf": tfidf, "model": model}, file)

# Load the model and vectorizer from the pickle file
def load_model_and_vectorizer(filepath):
    with open(filepath, "rb") as file:
        data = pickle.load(file)
    return data["tfidf"], data["model"]

# Check if the combined file exists
if os.path.exists(model_and_vectorizer_path):
    print("Loading saved model and vectorizer...")
    tfidf, rf_model = load_model_and_vectorizer(model_and_vectorizer_path)
else:
    print("Training new model...")
    with open(data_path, "r") as file:
        reviews = json.load(file)

    # Preprocess comments
    comments = [handle_negations(review["comment"]) for review in reviews]
    sentiments = [1 if review["sentiment"] == "positive" else 0 for review in reviews]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(comments, sentiments, test_size=0.25, random_state=42)

    # TF-IDF vectorization
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)
    X_train_tfidf = tfidf.fit_transform(X_train).toarray()
    X_test_tfidf = tfidf.transform(X_test).toarray()

    # Train Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_tfidf, y_train)

    # Evaluate the model
    y_pred = rf_model.predict(X_test_tfidf)
    y_prob = rf_model.predict_proba(X_test_tfidf)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    classification_rep = classification_report(y_test, y_pred)
    confusion_mat = confusion_matrix(y_test, y_pred)
    avg_precision = average_precision_score(y_test, y_prob)

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("Classification Report:")
    print(classification_rep)
    print("Confusion Matrix:")
    print(confusion_mat)
    print(f"Average Precision (AP): {avg_precision:.2f}")

    # Save TF-IDF vectorizer and model to a single file
    save_model_and_vectorizer(tfidf, rf_model, model_and_vectorizer_path)
    print(f"Model and vectorizer saved to {model_and_vectorizer_path}.")

# Predict sentiment for a new comment
def predict_sentiment_rf(comment):
    processed_comment = handle_negations(comment)
    processed_comment_tfidf = tfidf.transform([processed_comment]).toarray()
    prediction = rf_model.predict(processed_comment_tfidf)[0]
    return "positive" if prediction == 1 else "negative"

# Get user input and predict
user_comment = input("Please enter an example comment: ")
predicted_sentiment = predict_sentiment_rf(user_comment)
print(f"The predicted sentiment for the given review is: {predicted_sentiment}")
