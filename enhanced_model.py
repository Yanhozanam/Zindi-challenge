"""
Enhanced Climate Health Risk Prediction Model
Author: [Your Name]
Competition: AI4EAC Health Challenge
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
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

def enhanced_preprocess(df, is_train=True):
    """Enhanced preprocessing with more features"""
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['season'] = df['month'].apply(lambda x: 'Winter' if x in [12,1,2] else 
                                   'Spring' if x in [3,4,5] else 
                                   'Summer' if x in [6,7,8] else 'Fall')
    df['quarter'] = df['deathdate'].dt.quarter
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week
    
    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_extreme_high'] = (df['max_temperature'] > 32).astype(int)
    df['temp_extreme_low'] = (df['min_temperature'] < 8).astype(int)
    df['temp_extreme'] = ((df['max_temperature'] > 30) | (df['min_temperature'] < 10)).astype(int)
    
    df['heavy_rain'] = (df['precipitation'] > 5).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 1) & (df['precipitation'] <= 5)).astype(int)
    df['no_rain'] = (df['precipitation'] <= 1).astype(int)
    
    if 'elevation' in df.columns:
        df['elevation_temp'] = df['elevation'] * df['avg_temperature']
        df['elevation_precip'] = df['elevation'] * df['precipitation']
        df['elevation_squared'] = df['elevation'] ** 2
        df['elevation_category'] = pd.cut(df['elevation'], bins=[0, 500, 1000, 2000, 5000], 
                                        labels=['Low', 'Medium', 'High', 'Very_High'])
    
    df['temp_precip_interaction'] = df['avg_temperature'] * df['precipitation']
    df['age_temp_interaction'] = df['age'] * df['avg_temperature']
    df['age_precip_interaction'] = df['age'] * df['precipitation']
    
    df['climate_stress_index'] = (
        (df['max_temperature'] - 25) / 10 +  # Temperature stress
        df['precipitation'] / 5 +  # Rainfall stress
        (df['elevation'] / 1000) if 'elevation' in df.columns else 0  # Elevation stress
    )
    
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    le_season = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    df['season_encoded'] = le_season.fit_transform(df['season'])
    
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude', 
                       'elevation_category', 'season']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender, le_season

print("Enhanced preprocessing...")
X_train_full, le_zone, le_gender, le_season = enhanced_preprocess(train_df, is_train=True)
X_test, _, _, _ = enhanced_preprocess(test_df, is_train=False)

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

print("Training enhanced models...")

# Individual models
rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
lr = LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced')

# Ensemble model
ensemble = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
    voting='soft',
    weights=[2, 3, 1]  # Give more weight to gradient boosting
)

print("\nTraining ensemble model...")
ensemble.fit(X_train_scaled, y_train_split)

y_pred = ensemble.predict(X_val_scaled)
y_pred_proba = ensemble.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"Ensemble F1-Score: {f1:.4f}")
print(f"Ensemble ROC-AUC: {auc:.4f}")

if f1 >= 0.82:
    print("🎯 Target achieved! F1-Score >= 0.82")
else:
    print(f"⚠️  F1-Score: {f1:.4f} (Target: 0.82)")

print("Training on full dataset...")
ensemble.fit(scaler.transform(X_train_imputed), y_train)

print("Making predictions...")
test_pred_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= 0.5).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('enhanced_submission.csv', index=False)
print(f"Enhanced submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))

# Feature importance from Random Forest component
rf.fit(X_train_scaled, y_train_split)
if hasattr(rf, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X_train_imputed.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 important features:")
    print(feature_importance.head(15))
