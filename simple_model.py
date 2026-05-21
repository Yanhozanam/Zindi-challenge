
import csv
import math
from collections import defaultdict

def load_csv(filename):
    """Load CSV file into list of dictionaries"""
    data = []
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data

def safe_float(value):
    """Convert to float safely"""
    try:
        return float(value)
    except:
        return 0.0

def safe_int(value):
    """Convert to int safely"""
    try:
        return int(float(value))
    except:
        return 0

def preprocess_data(data, is_train=True):
    """Simple preprocessing"""
    processed = []
    
    for row in data:
        processed_row = {}
        
        processed_row['age'] = safe_float(row.get('age', 0))
        processed_row['avg_temperature'] = safe_float(row.get('avg_temperature', 0))
        processed_row['max_temperature'] = safe_float(row.get('max_temperature', 0))
        processed_row['min_temperature'] = safe_float(row.get('min_temperature', 0))
        processed_row['precipitation'] = safe_float(row.get('precipitation', 0))
        processed_row['latitude'] = safe_float(row.get('latitude', 0))
        processed_row['longitude'] = safe_float(row.get('longitude', 0))
        
        if 'elevation' in row:
            processed_row['elevation'] = safe_float(row.get('elevation', 0))
            processed_row['hot_days_30d'] = safe_float(row.get('hot_days_30d', 0))
            processed_row['max_daily_rain_30d'] = safe_float(row.get('max_daily_rain_30d', 0))
            processed_row['ndvi_30d'] = safe_float(row.get('ndvi_30d', 0))
            processed_row['rain_sum_30d'] = safe_float(row.get('rain_sum_30d', 0))
            processed_row['tavg_30d'] = safe_float(row.get('tavg_30d', 0))
    
        processed_row['temp_range'] = processed_row['max_temperature'] - processed_row['min_temperature']
        processed_row['temp_avg_max_min'] = (processed_row['max_temperature'] + processed_row['min_temperature']) / 2
        
        processed_row['zone_encoded'] = 1 if row.get('zone') == 'Rural' else 0
        processed_row['gender_encoded'] = 1 if row.get('gender') == 'Male' else 0
        
        if is_train and 'is_climate_sensitive' in row:
            processed_row['target'] = safe_int(row.get('is_climate_sensitive', 0))
        
        processed_row['ID'] = row.get('ID', '')
        
        processed.append(processed_row)
    
    return processed

def simple_logistic_regression(X, y, learning_rate=0.01, epochs=100):
    """Very simple logistic regression implementation"""
    n_samples = len(X)
    n_features = len(X[0]) if X else 0
    
    weights = [0.0] * n_features
    bias = 0.0
    
    for epoch in range(epochs):
        for i in range(n_samples):
            linear_output = bias
            for j in range(n_features):
                linear_output += weights[j] * X[i][j]
            
            prediction = 1.0 / (1.0 + math.exp(-linear_output))
            
            error = y[i] - prediction
            
            for j in range(n_features):
                weights[j] += learning_rate * error * X[i][j]
            bias += learning_rate * error
    
    return weights, bias

def predict_proba(X, weights, bias):
    """Predict probabilities"""
    predictions = []
    for i in range(len(X)):
        linear_output = bias
        for j in range(len(weights)):
            linear_output += weights[j] * X[i][j]
        
        prediction = 1.0 / (1.0 + math.exp(-linear_output))
        predictions.append(prediction)
    
    return predictions

def main():
    print("Loading data...")
    
    train_data = load_csv('Train.csv')
    test_data = load_csv('Test.csv')
    climate_features = load_csv('climate_features.csv')
    
    print(f"Train samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    print(f"Climate features: {len(climate_features)}")
    
    climate_lookup = {}
    for row in climate_features:
        key = (row['ID'], row['deathdate'])
        climate_lookup[key] = row
    
    for row in train_data + test_data:
        key = (row['ID'], row['deathdate'])
        if key in climate_lookup:
            row.update(climate_lookup[key])
    
    print("Preprocessing data...")
    train_processed = preprocess_data(train_data, is_train=True)
    test_processed = preprocess_data(test_data, is_train=False)
    
    feature_names = ['age', 'avg_temperature', 'max_temperature', 'min_temperature', 
                     'precipitation', 'latitude', 'longitude', 'temp_range', 'temp_avg_max_min',
                     'zone_encoded', 'gender_encoded']
    
    if 'elevation' in train_processed[0]:
        feature_names.extend(['elevation', 'hot_days_30d', 'max_daily_rain_30d', 
                            'ndvi_30d', 'rain_sum_30d', 'tavg_30d'])
    
    print(f"Using {len(feature_names)} features")
   
    X_train = [[row[feat] for feat in feature_names] for row in train_processed]
    y_train = [row['target'] for row in train_processed]
    X_test = [[row[feat] for feat in feature_names] for row in test_processed]
    
    print("Scaling features...")
    n_features = len(feature_names)
    means = [0.0] * n_features
    stds = [1.0] * n_features
    
    for j in range(n_features):
        values = [X_train[i][j] for i in range(len(X_train))]
        means[j] = sum(values) / len(values)
        
        variance = sum((x - means[j])**2 for x in values) / len(values)
        stds[j] = math.sqrt(variance) if variance > 0 else 1.0
    
    for i in range(len(X_train)):
        for j in range(n_features):
            X_train[i][j] = (X_train[i][j] - means[j]) / stds[j]
    
    for i in range(len(X_test)):
        for j in range(n_features):
            X_test[i][j] = (X_test[i][j] - means[j]) / stds[j]
    
    print("Training simple logistic regression...")
    weights, bias = simple_logistic_regression(X_train, y_train, learning_rate=0.01, epochs=50)
    
    print("Making predictions...")
    test_probabilities = predict_proba(X_test, weights, bias)
    test_predictions = [1 if prob >= 0.5 else 0 for prob in test_probabilities]
    
    print("Creating submission...")
    with open('submission.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'TargetF1', 'TargetRAUC'])
        
        for i, row in enumerate(test_processed):
            writer.writerow([row['ID'], test_predictions[i], test_probabilities[i]])
    
    print("Submission created successfully!")
    print(f"Predicted {sum(test_predictions)} out of {len(test_predictions)} as climate-sensitive")
    print(f"Average probability: {sum(test_probabilities)/len(test_probabilities):.4f}")

if __name__ == "__main__":
    main()
