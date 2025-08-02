import pandas as pd
import numpy as np

def simulate_health_data(file_path='health_data.csv', num_records=1000, anomaly_rate=0.05):
    """
    Simulates health data and saves it to a CSV file.
    
    Args:
        file_path (str): The path to save the generated CSV.
        num_records (int): The total number of data points to generate.
        anomaly_rate (float): The percentage of data points that will be anomalies.
    """
    # Generate a timestamp for each record
    timestamps = pd.date_range(start='2023-01-01', periods=num_records, freq='T')
    
    # Generate normal health data
    heart_rate_normal = np.random.normal(loc=75, scale=5, size=num_records)
    blood_oxygen_normal = np.random.normal(loc=97, scale=1, size=num_records)
    
    # Introduce anomalies
    num_anomalies = int(num_records * anomaly_rate)
    anomaly_indices = np.random.choice(num_records, size=num_anomalies, replace=False)
    
    # Create low heart rate and blood oxygen anomalies
    heart_rate_normal[anomaly_indices] = np.random.normal(loc=40, scale=3, size=num_anomalies)
    blood_oxygen_normal[anomaly_indices] = np.random.normal(loc=85, scale=2, size=num_anomalies)

    # Create a DataFrame
    data = {
        'timestamp': timestamps,
        'heart_rate': heart_rate_normal,
        'blood_oxygen': blood_oxygen_normal
    }
    df = pd.DataFrame(data)
    
    # Round the data for more realistic integers
    df['heart_rate'] = df['heart_rate'].round().astype(int)
    df['blood_oxygen'] = df['blood_oxygen'].round().astype(int)

    # Save to CSV
    df.to_csv(file_path, index=False)
    print(f"Successfully generated {num_records} records to {file_path}")

if __name__ == '__main__':
    simulate_health_data()