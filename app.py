from flask import Flask, render_template, jsonify
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import os

# Get the absolute path to the directory where this script is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Tell Flask to look for templates in a folder named 'templates' relative to this script
app = Flask(__name__, template_folder=os.path.join(base_dir, 'templates'))

# Try to load the trained model and data.
# The try-except blocks provide helpful feedback if the files are not found.
try:
    model = joblib.load(os.path.join(base_dir, 'anomaly_model.joblib'))
    print("Successfully loaded anomaly_model.joblib")
except FileNotFoundError:
    print("Error: 'anomaly_model.joblib' not found. Please run train_model.py first.")
    model = None

try:
    data_df = pd.read_csv(os.path.join(base_dir, 'health_data.csv'))
    print("Successfully loaded health_data.csv")
except FileNotFoundError:
    print("Error: 'health_data.csv' not found. Please run data_simulator.py first.")
    data_df = pd.DataFrame()


@app.route('/')
def home():
    """Renders the home page of the health monitoring system."""
    return render_template('index.html')


@app.route('/api/health_data')
def get_health_data():
    """API endpoint to get the latest health data and anomaly prediction."""
    if data_df.empty or model is None:
        return jsonify({
            'timestamp': str(datetime.now()),
            'heart_rate': 'N/A',
            'blood_oxygen': 'N/A',
            'status': 'System Error or Data Not Loaded'
        }), 500
        
    latest_data_point = data_df.iloc[-1]
    
    data_to_predict = np.array([[latest_data_point['heart_rate'], latest_data_point['blood_oxygen']]])
    
    prediction = model.predict(data_to_predict)
    
    status = 'Normal' if prediction[0] == 1 else 'Anomaly Detected!'
    
    response = {
        'timestamp': latest_data_point['timestamp'],
        'heart_rate': int(latest_data_point['heart_rate']),
        'blood_oxygen': int(latest_data_point['blood_oxygen']),
        'status': status
    }
    
    return jsonify(response)


if __name__ == '__main__':
    app.run(debug=True)