# Fake News Detection System

## Overview

This project is an NLP-based Fake News Detection System developed using Python, Machine Learning, and Flask. It classifies news articles as Real or Fake using TF-IDF Vectorization and Logistic Regression.

## Features

* News article classification
* TF-IDF feature extraction
* Logistic Regression model
* Confidence score prediction
* Reliability indicator
* Flask web application
* Model persistence using Pickle

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Flask
* HTML
* CSS

## Dataset

The model was trained using Fake News and True News datasets containing thousands of news articles.

Files:

* Fake.csv
* True.csv

## Project Structure

FAKENEWSDETECTION/

├── Fake.csv

├── True.csv

├── train.py

├── app.py

├── model.pkl

├── vectorizer.pkl

├── requirements.txt

├── templates/

│ └── index.html

├── static/

│ └── style.css

└── README.md

## Model Performance

* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF
* Accuracy: 98.3%

## Installation

1. Clone the repository

git clone <repository-url>

2. Install dependencies

pip install -r requirements.txt

3. Train the model

python train.py

4. Run the application

python app.py

5. Open in browser

http://127.0.0.1:5000

## Future Improvements

* BERT-based classification
* Real-time fact verification
* News API integration
* Cloud deployment

## Author

Sudheer Boddeti
B.Tech Artificial Intelligence & Data Science
