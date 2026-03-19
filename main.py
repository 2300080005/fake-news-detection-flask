import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 1: Load data (LOCAL FILES)
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

# Step 2: Add labels
fake["label"] = 0
real["label"] = 1

# Step 3: Combine + shuffle
df = pd.concat([fake, real])
df = df.sample(frac=1).reset_index(drop=True)

# Step 4: Combine title + text
df["content"] = df["title"] + " " + df["text"]

# Step 5: Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df["content"] = df["content"].apply(clean_text)

# Step 6: Vectorization
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X = vectorizer.fit_transform(df["content"])
y = df["label"]

# Step 7: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 9: Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Step 10: Prediction function
def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    result = model.predict(vector)
    return "REAL ✅" if result[0] == 1 else "FAKE ❌"

# Test
print(predict_news("Breaking: Government launches new scheme"))
print(predict_news("Aliens landed in India yesterday"))