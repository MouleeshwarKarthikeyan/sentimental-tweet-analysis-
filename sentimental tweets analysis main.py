import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from textblob import TextBlob
from collections import Counter
import os

# ---------------------- SETUP ----------------------

# Download NLTK stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------------------- LOAD DATA ----------------------

# File path to your CSV file
csv_path = r"D:\works\emotion_analysis\all_tweets.csv"

# Check if file exists and is not empty
if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
    raise ValueError("CSV file does not exist or is empty. Please check the file path and contents.")

# Load the dataset
df = pd.read_csv(csv_path)

# Try to auto-rename common alternative column names
column_renames = {
    'Tweet': 'text',
    'Text': 'text',
    'Message': 'text',
    'Sentiment': 'label',
    'Polarity': 'label',
    'Username': 'user',
    'User': 'user'
}
df.rename(columns=column_renames, inplace=True)

# Check for required columns after renaming
required_cols = {'text', 'label', 'user'}
if not required_cols.issubset(df.columns):
    raise ValueError(f"CSV file must contain columns: {required_cols}. Found: {df.columns.tolist()}")

# Map labels to readable categories
df['label'] = df['label'].map({0: 'Negative', 2: 'Neutral', 4: 'Positive'}).fillna('Neutral')

# ---------------------- TEXT CLEANING ----------------------

def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)     # Remove mentions
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove punctuation/special chars
    text = text.lower()
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df['clean_text'] = df['text'].astype(str).apply(clean_text)

# ---------------------- TRAIN / TEST SPLIT ----------------------

X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], df['label'], test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------- NAIVE BAYES MODEL ----------------------

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=['Negative', 'Neutral', 'Positive'])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Neutral', 'Positive'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Naive Bayes")
plt.show()

# ---------------------- TEXTBLOB SENTIMENT ANALYSIS ----------------------

def detect_emotion(sentence):
    polarity = TextBlob(sentence).sentiment.polarity
    if polarity >= 0.5:
        return "Joy"
    elif 0.2 <= polarity < 0.5:
        return "Content"
    elif -0.2 < polarity < 0.2:
        return "Neutral"
    elif -0.5 < polarity <= -0.2:
        return "Sad"
    else:
        return "Angry"

df['emotion'] = df['text'].astype(str).apply(detect_emotion)

# ---------------------- USER-LEVEL SENTIMENT ANALYSIS ----------------------

user_sentiments = {}

def analyze_user_sentiments(df_users):
    for _, row in df_users.iterrows():
        user_id = row['user']
        tweet = str(row['text'])
        emotion = detect_emotion(tweet)
        if user_id not in user_sentiments:
            user_sentiments[user_id] = []
        user_sentiments[user_id].append(emotion)

# Analyze sentiments per user
analyze_user_sentiments(df)

# Show sample output
print("\nIndividual Sentiment Analysis (Sample Users):")
for user, sentiments in list(user_sentiments.items())[:5]:
    sentiment_count = Counter(sentiments)
    print(f"User {user}: {dict(sentiment_count)}")

# ---------------------- VISUALIZE TEXTBLOB EMOTION DISTRIBUTION ----------------------

emotion_count = Counter(df['emotion'])

# Pie Chart
plt.figure(figsize=(8, 8))
plt.pie(emotion_count.values(), labels=emotion_count.keys(), autopct='%1.1f%%', startangle=140)
plt.title("Emotion Distribution of Tweets (TextBlob)")
plt.axis('equal')
plt.show()

# Bar Chart
plt.figure(figsize=(10, 6))
plt.bar(emotion_count.keys(), emotion_count.values(), color=['gold', 'yellowgreen', 'lightcoral', 'lightskyblue', 'lightgreen'])
plt.xlabel('Emotions', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Emotion Frequency Distribution (TextBlob)', fontsize=14)
plt.xticks(rotation=45)
plt.show()

# ---------------------- COMBINED DISTRIBUTION ----------------------

def map_emotion_to_sentiment(emotion):
    if emotion in ['Joy', 'Content']:
        return 'Positive'
    elif emotion == 'Neutral':
        return 'Neutral'
    else:
        return 'Negative'

mapped_emotions = df['emotion'].apply(map_emotion_to_sentiment)
combined_sentiment_count = Counter(mapped_emotions)

# Pie Chart for mapped sentiments
plt.figure(figsize=(8, 8))
plt.pie(combined_sentiment_count.values(), labels=combined_sentiment_count.keys(), autopct='%1.1f%%', startangle=140)
plt.title("Mapped Sentiment Distribution (TextBlob Emotions)")
plt.axis('equal')
plt.show()

# ---------------------- EXPORT PREDICTIONS TO CSV ----------------------

df_results = pd.DataFrame({
    'Original Text': X_test,
    'NaiveBayes Prediction': y_pred,
    'TextBlob Emotion': [detect_emotion(text) for text in X_test]
})
df_results.to_csv("tweet_sentiment_predictions.csv", index=False)
print("\nPredictions saved to 'tweet_sentiment_predictions.csv'")