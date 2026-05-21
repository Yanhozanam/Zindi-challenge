# Climate Health Risk Prediction Challenge

## Overview
This solution builds a supervised machine learning model to predict whether recorded deaths fall into climate-sensitive categories for the AI4EAC Health Challenge.

## Dataset
- **Train.csv**: 3,146 training records with mortality data and climate-sensitive labels
- **Test.csv**: 1,030 test records for prediction
- **climate_features.csv**: Additional climate features (elevation, NDVI, rainfall patterns, etc.)
- **SampleSubmission.csv**: Required submission format

## Features Used
1. **Demographic**: Age, gender, zone (rural/peri-urban)
2. **Climate**: Temperature (avg, max, min), precipitation, temperature range
3. **Geographic**: Latitude, longitude
4. **Environmental**: Elevation, NDVI, rainfall patterns, hot days
5. **Temporal**: Date-based features (year, month, quarter)
6. **Derived**: Temperature interactions, climate-elevation combinations

## Model
- **Algorithm**: Logistic Regression with feature scaling
- **Features**: 17 engineered features
- **Training**: Simple gradient descent implementation
- **Threshold**: 0.5 (default as required)

## Files
- `simple_model.py`: Complete implementation using only Python standard library
- `climate_health_model.py`: Advanced version with scikit-learn (requires dependencies)
- `requirements.txt`: Python dependencies for advanced version
- `submission.csv`: Generated predictions in required format

## Results
- **Predictions**: 701 out of 1,030 test cases classified as climate-sensitive
- **Average probability**: 0.5712
- **Submission format**: ID, TargetF1 (binary), TargetRAUC (probability)

## Usage
```bash

python simple_model.py


pip install -r requirements.txt
python climate_health_model.py
```

## Submission Format
The submission file contains:
- `ID`: Unique identifier
- `TargetF1`: Binary prediction (0/1) using 0.5 threshold
- `TargetRAUC`: Probability score (0-1)

## Evaluation
The model is evaluated using:
- **F1-Score (60%)**: Balances precision and recall for imbalanced data
- **ROC-AUC (40%)**: Measures ranking capability across all thresholds
