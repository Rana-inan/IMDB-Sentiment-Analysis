import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load the JSON file
file_path = 'cleaned_data.json'  # Update the file path accordingly

with open(file_path, 'r', encoding='utf-8') as file:
    data = json.load(file)

# If the data is a single JSON object, wrap it in a list
if isinstance(data, dict):
    data = [data]

# Convert the data into a DataFrame
df = pd.DataFrame(data)

# 1. Sentiment Distribution
sentiment_counts = df['sentiment'].value_counts()
print("Sentiment Distribution:")
print(sentiment_counts)

# Bar chart for sentiment distribution
sentiment_counts.plot(kind='bar', title='Sentiment Distribution', color=['green', 'red'])
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# 2. Calculate Word and Character Counts
df['word_count'] = df['comment'].apply(lambda x: len(x.split()))
df['char_count'] = df['comment'].apply(len)

# Word count distribution
print("\nWord Count Statistics:")
print(df['word_count'].describe())

df['word_count'].plot(kind='hist', bins=20, title='Word Count Distribution', color='blue')
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.show()

# Character count distribution
print("\nCharacter Count Statistics:")
print(df['char_count'].describe())

df['char_count'].plot(kind='hist', bins=20, title='Character Count Distribution', color='purple')
plt.xlabel("Character Count")
plt.ylabel("Frequency")
plt.show()

# 3. Word Count vs Sentiment Analysis
sentiment_word_count = df.groupby('sentiment')['word_count'].mean()
print("\nAverage Word Count by Sentiment:")
print(sentiment_word_count)

sentiment_word_count.plot(kind='bar', title='Average Word Count by Sentiment', color=['green', 'red'])
plt.ylabel("Average Word Count")
plt.show()

# 4. Most Frequent Words for Positive Comments
positive_comments = df[df['sentiment'] == 'positive']['comment']
vectorizer_positive = CountVectorizer(max_features=10, stop_words='english')
X_positive = vectorizer_positive.fit_transform(positive_comments)
positive_word_freq = np.asarray(X_positive.sum(axis=0)).flatten()

positive_words = vectorizer_positive.get_feature_names_out()
positive_word_frequency = pd.DataFrame({'Word': positive_words, 'Frequency': positive_word_freq}).sort_values(by='Frequency', ascending=False)

print("\nMost Frequent Words in Positive Comments:")
print(positive_word_frequency)

positive_word_frequency.plot(kind='bar', x='Word', y='Frequency', title='Most Frequent Words in Positive Comments', color='green')
plt.ylabel("Frequency")
plt.show()

# 5. Word Cloud for Positive Comments
positive_text = " ".join(positive_comments)
positive_wordcloud = WordCloud(stopwords=ENGLISH_STOP_WORDS, background_color='white', colormap='Greens', width=800, height=400).generate(positive_text)

plt.figure(figsize=(10, 6))
plt.imshow(positive_wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud for Positive Comments", fontsize=16)
plt.show()

# 6. Most Frequent Words for Negative Comments
negative_comments = df[df['sentiment'] == 'negative']['comment']
vectorizer_negative = CountVectorizer(max_features=10, stop_words='english')
X_negative = vectorizer_negative.fit_transform(negative_comments)
negative_word_freq = np.asarray(X_negative.sum(axis=0)).flatten()

negative_words = vectorizer_negative.get_feature_names_out()
negative_word_frequency = pd.DataFrame({'Word': negative_words, 'Frequency': negative_word_freq}).sort_values(by='Frequency', ascending=False)

print("\nMost Frequent Words in Negative Comments:")
print(negative_word_frequency)

negative_word_frequency.plot(kind='bar', x='Word', y='Frequency', title='Most Frequent Words in Negative Comments', color='red')
plt.ylabel("Frequency")
plt.show()

# 7. Word Cloud for Negative Comments
negative_text = " ".join(negative_comments)
negative_wordcloud = WordCloud(stopwords=ENGLISH_STOP_WORDS, background_color='white', colormap='Reds', width=800, height=400).generate(negative_text)

plt.figure(figsize=(10, 6))
plt.imshow(negative_wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud for Negative Comments", fontsize=16)
plt.show()

# 8. Most Frequent Words for All Comments
vectorizer_general = CountVectorizer(max_features=10, stop_words='english')
X_general = vectorizer_general.fit_transform(df['comment'])
general_word_freq = np.asarray(X_general.sum(axis=0)).flatten()

general_words = vectorizer_general.get_feature_names_out()
general_word_frequency = pd.DataFrame({'Word': general_words, 'Frequency': general_word_freq}).sort_values(by='Frequency', ascending=False)

print("\nMost Frequent Words in All Comments:")
print(general_word_frequency)

general_word_frequency.plot(kind='bar', x='Word', y='Frequency', title='Most Frequent Words in All Comments', color='orange')
plt.ylabel("Frequency")
plt.show()

# 9. Word Cloud for All Comments
all_text = " ".join(df['comment'])
general_wordcloud = WordCloud(stopwords=ENGLISH_STOP_WORDS, background_color='white', colormap='Blues', width=800, height=400).generate(all_text)

plt.figure(figsize=(10, 6))
plt.imshow(general_wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud for All Comments", fontsize=16)
plt.show()
