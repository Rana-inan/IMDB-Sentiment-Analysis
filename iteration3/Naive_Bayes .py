import json
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, average_precision_score
import os

# Preprocessing function to handle negations
def handle_negations(text):
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)  # Converts 'not good' to 'not_good'
    text = re.sub(r"\bno\s+(\w+)", r"no_\1", text)    # Converts 'no good' to 'no_good'
    return text

# Sentiment lexicon
sentiment_lexicon = {
    "not_good": "negative",
    "not_bad": "positive",
    "not_worst": "positive",
    "not_amazing": "negative",
    "not_terrible": "positive"
}

# Enhanced lexicon-based prediction to handle conflicting phrases
def lexicon_based_resolution(text):
    positive_markers = ["not_bad", "not_worst", "not_terrible"]
    negative_markers = ["worst", "not_amazing"]
    positive_count = sum(word in text for word in positive_markers)
    negative_count = sum(word in text for word in negative_markers)

    if positive_count > negative_count:
        return "positive"
    elif negative_count > positive_count:
        return "negative"
    return None  # Ambiguous case, let the model decide

# Lexicon-based sentiment prediction
def lexicon_based_prediction(text):
    resolved_sentiment = lexicon_based_resolution(text)
    if resolved_sentiment:
        return resolved_sentiment
    for word, sentiment in sentiment_lexicon.items():
        if word in text:
            return sentiment
    return None

# Load dataset
file_path = 'cleaned_data.json'  # Update this to the correct path
model_path = 'Naive_BayesModel.txt'

# Check if model already exists
if os.path.exists(model_path):
    print("Loading the saved model...")
    with open(model_path, 'r') as model_file:
        model_data = json.load(model_file)
        best_model = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_df=model_data['tfidf']['max_df'], min_df=model_data['tfidf']['min_df'])),
            ('nb', MultinomialNB(alpha=model_data['nb']['alpha']))
        ])
        best_model.fit(model_data['X_train'], model_data['y_train'])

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

    # Create a pipeline with TF-IDF and MultinomialNB
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),  # TF-IDF with unigrams and bigrams
        ('nb', MultinomialNB())  # Naive Bayes classifier
    ])

    # Define hyperparameter grid for GridSearch
    param_grid = {
        'tfidf__max_df': [0.7, 0.8, 0.9],
        'tfidf__min_df': [1, 2, 3],
        'nb__alpha': [0.1, 0.5, 1.0]  # Smoothing parameter for Naive Bayes
    }

    # GridSearchCV for hyperparameter tuning
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', verbose=1, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    # Save the best model manually
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    classification_rep = classification_report(y_test, y_pred, target_names=["Negative", "Positive"], output_dict=False)
    confusion_mat = confusion_matrix(y_test, y_pred).tolist()  # Save as a list for JSON compatibility
    avg_precision = average_precision_score(y_test, y_prob)

    model_data = {
        'tfidf': {
            'max_df': grid_search.best_params_['tfidf__max_df'],
            'min_df': grid_search.best_params_['tfidf__min_df']
        },
        'nb': {
            'alpha': grid_search.best_params_['nb__alpha']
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
def predict_sentiment(comment):
    # Apply lexicon-based prediction first
    lexicon_result = lexicon_based_prediction(handle_negations(comment))
    if lexicon_result:
        return lexicon_result

    # Apply model-based prediction
    processed_comment = handle_negations(comment)
    prediction = best_model.predict([processed_comment])[0]
    return "positive" if prediction == 1 else "negative"

# Get user input and predict
user_comment = input("Please enter an example comment: ")
predicted_sentiment = predict_sentiment(user_comment)
print(f"The predicted sentiment for the given review is: {predicted_sentiment}")
