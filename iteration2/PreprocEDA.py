import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Function to create a word cloud
def generate_wordcloud(text, title, color):
    wordcloud = WordCloud(width=800, height=400, 
                          background_color="black", 
                          stopwords='english',
                          colormap=color, 
                          max_words=100).generate(" ".join(text))
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title(title, fontsize=18)
    plt.show()

# 1. Read the JSON file and convert it into a DataFrame
with open('cleaned_data.json', 'r') as file:  # Replace with your actual file path
    data = json.load(file)

# Convert the data into a DataFrame
df = pd.DataFrame(data)

# 2. Sentiment Distribution
sentiment_counts = df['sentiment'].value_counts()
print("Sentiment Distribution:")
print(sentiment_counts)

# Bar chart for sentiment distribution
plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind='bar', title='Sentiment Distribution', color=['green', 'red'])
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 3. Calculate Word and Character Counts
df['word_count'] = df['comment'].apply(lambda x: len(x.split()))
df['char_count'] = df['comment'].apply(len)

# Word count distribution
print("\nWord Count Statistics:")
print(df['word_count'].describe())

plt.figure(figsize=(8, 5))
df['word_count'].plot(kind='hist', bins=20, title='Word Count Distribution', color='blue')
plt.xlabel("Word Count")
plt.ylabel("Frequency")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Character count distribution
print("\nCharacter Count Statistics:")
print(df['char_count'].describe())

plt.figure(figsize=(8, 5))
df['char_count'].plot(kind='hist', bins=20, title='Character Count Distribution', color='purple')
plt.xlabel("Character Count")
plt.ylabel("Frequency")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 4. Word Count vs Sentiment Analysis
sentiment_word_count = df.groupby('sentiment')['word_count'].mean()
print("\nAverage Word Count:")
print(sentiment_word_count)

plt.figure(figsize=(8, 5))
sentiment_word_count.plot(kind='bar', title='Average Word Count by Sentiment', color=['green', 'red'])
plt.ylabel("Average Word Count")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# 5. Generate Word Clouds for Positive, Negative, and General Sentiments
# Separate Positive and Negative Comments
positive_comments = df[df['sentiment'] == 'positive']['comment']
negative_comments = df[df['sentiment'] == 'negative']['comment']
all_comments = df['comment']

# Generate Word Clouds
generate_wordcloud(positive_comments, "Positive Reviews Words", "viridis")
generate_wordcloud(negative_comments, "Negative Reviews Words", "autumn")
generate_wordcloud(all_comments, "Most Used Words in All Comments", "cool")

# 6. Top Words Analysis (Bar Chart for Positive and Negative Comments)
# Function for Top Words Bar Charts
def plot_top_words(vectorizer, comments, title, color):
    X = vectorizer.fit_transform(comments)
    word_freq = np.asarray(X.sum(axis=0)).flatten()
    words = vectorizer.get_feature_names_out()
    
    word_frequency = pd.DataFrame({'Word': words, 'Frequency': word_freq}).sort_values(by='Frequency', ascending=False)
    print(f"\nMost Frequent Words in {title}:")
    print(word_frequency.head(10))
    
    plt.figure(figsize=(8, 5))
    plt.bar(word_frequency['Word'][:10], word_frequency['Frequency'][:10], color=color)
    plt.title(f"Most Frequent Words in {title}")
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# Positive Comments
plot_top_words(CountVectorizer(max_features=10, stop_words='english'), 
               positive_comments, "Positive Comments", "green")

# Negative Comments
plot_top_words(CountVectorizer(max_features=10, stop_words='english'), 
               negative_comments, "Negative Comments", "red")

# General Comments
plot_top_words(CountVectorizer(max_features=10, stop_words='english'), 
               all_comments, "All Comments", "orange")

# 7. Character Count Comparison by Sentiment
plt.figure(figsize=(8, 5))
plt.bar(['Positive', 'Negative'], 
        [df[df['sentiment'] == 'positive']['char_count'].mean(), 
         df[df['sentiment'] == 'negative']['char_count'].mean()],
        color=['green', 'red'])
plt.title("Average Character Count by Sentiment")
plt.ylabel("Average Character Count")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
