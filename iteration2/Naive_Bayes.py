import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Veri setini dosyadan yükleme ve ayrıştırma
with open('cleaned_data.json', 'r') as file:
    reviews = json.load(file)

# Yorumları ve etiketleri ayrıştırma
comments = [review["comment"] for review in reviews]
sentiments = [1 if review["sentiment"] == "positive" else 0 for review in reviews]

# Veriyi eğitim ve test setlerine ayırma
X_train, X_test, y_train, y_test = train_test_split(comments, sentiments, test_size=0.25, random_state=42)

# Özellik çıkarımı (Bag-of-Words yöntemi)
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Naive Bayes modelini eğitme
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Test seti üzerinde tahmin yapma
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Yeni bir yorum için tahmin fonksiyonu
def predict_sentiment(comment):
    comment_vec = vectorizer.transform([comment])
    prediction = model.predict(comment_vec)[0]
    return "positive" if prediction == 1 else "negative"

# Kullanıcıdan yorum al ve sonucu tahmin et
user_comment = input("Please enter an example comment: ")
predicted_sentiment = predict_sentiment(user_comment)
print(f"The predicted sentiment for the given review is: {predicted_sentiment}")
