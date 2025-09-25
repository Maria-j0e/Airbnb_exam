# -*- coding: utf-8 -*-
"""Flask App for Airbnb Price Prediction with Price Range"""

from flask import Flask, request, render_template, url_for
import pickle
import pandas as pd
import numpy as np
import os

# Initialize the Flask application
app = Flask(__name__)

# Load your trained model from the Data folder
model_path = os.path.join('Data', 'sm_model.pkl')
model = pickle.load(open(model_path, 'rb'))

@app.route('/')
def home():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the prediction request and returns a price range."""
    try:
        # Extract features from the form
        number_of_reviews = float(request.form['number_of_reviews'])
        reviews_per_month = float(request.form['reviews_per_month'])
        beds = float(request.form['beds'])

        # Prepare input for prediction
        input_data = np.array([[number_of_reviews, reviews_per_month, beds]])

        # Make prediction
        predicted_price = model.predict(input_data)[0]

        # Calculate ±10% price range
        lower_bound = predicted_price * 0.9
        upper_bound = predicted_price * 1.1

        # Format result
        result_text = f"Estimated Price Range: ₹{lower_bound:,.2f} – ₹{upper_bound:,.2f}"

    except Exception as e:
        print("An error occurred:", e)
        result_text = f"An error occurred: {e}"

    return render_template('index.html', prediction_text=result_text)

if __name__ == "__main__":
    app.run(debug=True)
