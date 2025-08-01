# Task 4: Analyze and visualize sentiment patterns in social media data

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from textblob import TextBlob

# 1. Generate a sample social media dataset
data = {
    'id': list(range(1, 11)),
    'text': [
        "I love this brand! Absolutely amazing service.",
        "Worst product ever. Totally disappointed.",
        "It was okay, not great but not bad.",
        "Customer service was fantastic!",
        "I hate how slow their app is.",
        "Neutral opinion – nothing to complain or praise.",
        "Awesome experience! Highly recommend.",
        "Terrible packaging, came damaged.",
        "Pretty decent overall.",
        "Superb quality and timely delivery!"
    ]
}

df = pd.DataFrame(data)

# Save dataset to CSV
df.to_csv("twitter_sentiment.csv", index=False)
print("✅ CSV file 'twitter_sentiment.csv' created successfully.")

# 2. Load dataset
df = pd.read_csv("twitter_sentiment.csv")

# 3. Perform Sentiment Analysis using TextBlob
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["text"].apply(get_sentiment)

# Show data
print("\n📊 Sample Analyzed Data:")
print(df[["text", "Sentiment"]])

# 4. Visualize Sentiment Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Sentiment", data=df, palette="viridis")
plt.title("Sentiment Distribution of Social Media Posts")
plt.xlabel("Sentiment")
plt.ylabel("Number of Posts")
plt.tight_layout()
plt.show()
