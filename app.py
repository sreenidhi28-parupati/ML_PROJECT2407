from flask import Flask, request, render_template
import json
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

# Load saved metrics if available
try:
    with open('metrics.json', 'r', encoding='utf-8') as f:
        metrics = json.load(f)
except FileNotFoundError:
    metrics = {'accuracy': None}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get input values from form
    followers = float(request.form['followers'])
    likes = float(request.form['likes'])
    shares = float(request.form['shares'])
    views = float(request.form['views'])
    comments = float(request.form['comments'])
    hashtags = float(request.form['hashtags'])
    post_length = float(request.form['post_length'])

    # Prepare input for model
    input_features = np.array([[followers, likes, shares, views, comments, hashtags, post_length]])

    # Make prediction
    prediction = model.predict(input_features)[0]

    # Return result
    return render_template(
        'result.html',
        prediction=prediction,
        accuracy=metrics.get('accuracy')
    )

if __name__ == '__main__':
    app.run(debug=True)