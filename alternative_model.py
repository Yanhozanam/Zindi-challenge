"""
Alternative Climate Health Risk Prediction Model
Author: [Your Name]
Competition: AI4EAC Health Challenge
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Climate features shape: {climate_features.shape}")

print("\nTarget distribution:")
print(train_df['is_climate_sensitive'].value_counts(normalize=True))

climate_features = climate_features.drop(columns=['deathdate'])

train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

print(f"\nAfter merging climate features:")
print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

def preprocess_alternative(df, is_train=True):
    """Alternative preprocessing approach"""
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['season'] = df['month'].apply(lambda x: 'Winter' if x in [12,1,2] else 
                                   'Spring' if x in [3,4,5] else 
                                   'Summer' if x in [6,7,8] else 'Fall')
    
    df['age_group'] = pd.cut(df['age'], bins=[0, 18, 40, 60, 100], labels=['Child', 'Adult', 'Middle', 'Senior'])
    
    df['temp_extreme'] = ((df['max_temperature'] > 30) | (df['min_temperature'] < 10)).astype(int)
    df['heavy_rain'] = (df['precipitation'] > 5).astype(int)
    
    if 'elevation' in df.columns:
        df['elevation_category'] = pd.cut(df['elevation'], bins=[0, 500, 1000, 2000, 5000], 
                                        labels=['Low', 'Medium', 'High', 'Very_High'])
    
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    le_season = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    df['season_encoded'] = le_season.fit_transform(df['season'])
    
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude', 
                       'age_group', 'elevation_category', 'season']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender, le_season

print("Preprocessing alternative features...")
X_train_full, le_zone, le_gender, le_season = preprocess_alternative(train_df, is_train=True)
X_test, _, _, _ = preprocess_alternative(test_df, is_train=False)

y_train = X_train_full['is_climate_sensitive']
X_train = X_train_full.drop('is_climate_sensitive', axis=1)

print("Handling missing values...")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

print(f"Final train shape: {X_train_imputed.shape}")
print(f"Final test shape: {X_test_imputed.shape}")

X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_imputed, y_train, test_size=0.2, random_state=42, stratify=y_train
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_val_scaled = scaler.transform(X_val_split)
X_test_scaled = scaler.transform(X_test_imputed)

print("Training alternative model...")
rf_model = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train_split)

y_pred = rf_model.predict(X_val_scaled)
y_pred_proba = rf_model.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"F1-Score: {f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")

print("Training on full dataset...")
rf_model.fit(scaler.transform(X_train_imputed), y_train)

print("Making predictions...")
test_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= 0.5).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('alternative_submission.csv', index=False)
print(f"Alternative submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))

if hasattr(rf_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X_train_imputed.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 important features:")
    print(feature_importance.head(10))
