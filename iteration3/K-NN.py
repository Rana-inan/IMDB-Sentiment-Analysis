import json
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, average_precision_score
import os
import numpy as np
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'  # Burada 4 yerine bilgisayarınızdaki mantıksal çekirdek sayısını yazabilirsiniz.



# Preprocessing function to handle negations
def handle_negations(text):
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)  # Converts 'not good' to 'not_good'
    text = re.sub(r"\bno\s+(\w+)", r"no_\1", text)    # Converts 'no good' to 'no_good'
    return text

# Load dataset
file_path = 'cleaned_data.json'  # Update this to the correct path
model_path = 'knn_model_manual_save.json'

# Check if model already exists
if os.path.exists(model_path):
    print("Loading the saved model...")

    with open(model_path, 'r') as model_file:
        model_data = json.load(model_file)

    # Load TF-IDF vectorizer and data
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=10000)
    X_train = np.array(model_data['X_train'])
    y_train = np.array(model_data['y_train'])

    # Recreate and train the model
    knn_model = KNeighborsClassifier(n_neighbors=model_data['knn']['n_neighbors'])
    knn_model.fit(tfidf.fit_transform(X_train).toarray(), y_train)

    # Print saved metrics
    print(f"Model Accuracy (from saved data): {model_data['metrics']['accuracy'] * 100:.2f}%")
    print("Classification Report (from saved data):")
    print(model_data['metrics']['classification_report'])
    print("Confusion Matrix (from saved data):")
    print(model_data['metrics']['confusion_matrix'])
    print(f"Average Precision (AP) (from saved data): {model_data['metrics']['average_precision']:.2f}")
else:
    print("Training a new model...")

    with open(file_path, 'r') as file:
        reviews = json.load(file)

    # Apply negation handling
    comments = [handle_negations(review["comment"]) for review in reviews]
    sentiments = [1 if review["sentiment"] == "positive" else 0 for review in reviews]

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(comments, sentiments, test_size=0.25, random_state=42)

    # TF-IDF Transformation
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=10000)
    X_train_tfidf = tfidf.fit_transform(X_train).toarray()
    X_test_tfidf = tfidf.transform(X_test).toarray()

    # Train K-NN model
    knn_model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    knn_model.fit(X_train_tfidf, y_train)

    # Evaluate model
    y_pred = knn_model.predict(X_test_tfidf)
    y_prob = knn_model.predict_proba(X_test_tfidf)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    classification_rep = classification_report(y_test, y_pred, target_names=["Negative", "Positive"])
    confusion_mat = confusion_matrix(y_test, y_pred).tolist()  # Save as a list for JSON compatibility
    avg_precision = average_precision_score(y_test, y_prob)

    # Save model details
    model_data = {
        'knn': {
            'n_neighbors': 5
        },
        'X_train': X_train,
        'y_train': y_train,
        'metrics': {
            'accuracy': accuracy,
            'classification_report': classification_rep,
            'confusion_matrix': confusion_mat,
            'average_precision': avg_precision
        }
    }
    with open(model_path, 'w') as model_file:
        json.dump(model_data, model_file)
    print(f"Model saved to {model_path}")

    # Print metrics
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("Classification Report:")
    print(classification_rep)
    print("Confusion Matrix:")
    print(confusion_mat)
    print(f"Average Precision (AP): {avg_precision:.2f}")

# Predict sentiment for a new comment
def predict_sentiment_knn(comment):
    processed_comment = handle_negations(comment)
    processed_comment_tfidf = tfidf.transform([processed_comment]).toarray()
    prediction = knn_model.predict(processed_comment_tfidf)[0]
    return "positive" if prediction == 1 else "negative"

# Get user input and predict
user_comment = input("Please enter an example comment: ")
predicted_sentiment = predict_sentiment_knn(user_comment)
print(f"The predicted sentiment for the given review is: {predicted_sentiment}")
