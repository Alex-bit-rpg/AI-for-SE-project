import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

def train_anomaly_detection_model(data_path='health_data.csv', model_path='anomaly_model.joblib'):
    """
    Loads data, trains an Isolation Forest model, and saves it.
    
    Args:
        data_path (str): Path to the health data CSV file.
        model_path (str): Path to save the trained model.
    """
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: The file {data_path} was not found. Please run data_simulator.py first.")
        return

    # Select features for anomaly detection
    features = ['heart_rate', 'blood_oxygen']
    X = df[features]

    # Initialize and train the Isolation Forest model
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X)

    # Save the trained model to a file
    joblib.dump(model, model_path)
    print(f"Successfully trained and saved the model to {model_path}")

if __name__ == '__main__':
    train_anomaly_detection_model()