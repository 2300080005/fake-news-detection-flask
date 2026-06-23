from flask import Flask, render_template, request
import pickle
import re
import string

app = Flask(__name__)

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    if len(news.split()) < 15:
        return render_template(
            'index.html',
            error="Please enter at least 15 words for reliable prediction.",
            news_text=news
        )

    cleaned_news = clean_text(news)

    news_vector = vectorizer.transform([cleaned_news])

    prediction = model.predict(news_vector)

    probability = model.predict_proba(news_vector)

    confidence = round(max(probability[0]) * 100, 2)

    if confidence >= 90:
        reliability = "High"
    elif confidence >= 75:
        reliability = "Medium"
    else:
        reliability = "Low"

    result = "REAL NEWS" if prediction[0] == 1 else "FAKE NEWS"

    return render_template(
        'index.html',
        prediction=result,
        confidence=confidence,
        reliability=reliability,
        news_text=news
    )


if __name__ == "__main__":
    app.run(debug=True)