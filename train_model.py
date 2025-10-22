import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Example training dataset (replace with real dataset if available)
X_train = [
    "free money offer now",
    "click this link to win prize",
    "get cheap loans today",
    "hello friend how are you",
    "let’s meet for lunch tomorrow",
    "are you coming to the office?"
]
y_train = [1, 1, 1, 0, 0, 0]  # 1 = spam, 0 = not spam

# Train vectorizer
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)

# Train Naive Bayes
mnb = MultinomialNB()
mnb.fit(X_train_tfidf, y_train)

# Save trained vectorizer & model
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))
pickle.dump(mnb, open("model.pkl", "wb"))

print("✅ Model & Vectorizer saved successfully!")
