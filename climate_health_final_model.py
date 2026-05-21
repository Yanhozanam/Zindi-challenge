import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')


print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')
sample_submission = pd.read_csv('SampleSubmission.csv')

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

print("\nMissing values in train:")
print(train_df.isnull().sum()[train_df.isnull().sum() > 0])
print("\nMissing values in test:")
print(test_df.isnull().sum()[test_df.isnull().sum() > 0])

def preprocess_data(df, is_train=True):
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['death_year'] = df['deathdate'].dt.year
    df['death_month'] = df['deathdate'].dt.month
    df['death_day'] = df['deathdate'].dt.day
    df['death_dayofweek'] = df['deathdate'].dt.dayofweek
    df['death_quarter'] = df['deathdate'].dt.quarter
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    
    df['age_squared'] = df['age'] ** 2
    df['age_log'] = np.log1p(df['age'])
    
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temperature_range'] = df['temp_range']
    df['is_rainy_day_current'] = (df['precipitation'] > 0).astype(int)
  
    if 'elevation' in df.columns:
        df['elevation_temp'] = df['elevation'] * df['avg_temperature']
        df['elevation_precip'] = df['elevation'] * df['precipitation']
    
   
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
 
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender

print("Preprocessing data...")
X_train_full, le_zone, le_gender = preprocess_data(train_df, is_train=True)
X_test, _, _ = preprocess_data(test_df, is_train=False)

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

models = {
    'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42),
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
}

print("Training models...")
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
   
    model.fit(X_train_scaled, y_train_split)
   
    y_pred = model.predict(X_val_scaled)
    y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
    
   
    f1 = f1_score(y_val_split, y_pred)
    auc = roc_auc_score(y_val_split, y_pred_proba)
    
    results[name] = {
        'f1': f1,
        'auc': auc,
        'model': model
    }
    
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

selected_model_name = max(results.keys(), key=lambda x: results[x]['f1']*0.6 + results[x]['auc']*0.4)
selected_model = results[selected_model_name]['model']

print(f"\nSelected model: {selected_model_name}")
print(f"F1: {results[selected_model_name]['f1']:.4f}")
print(f"AUC: {results[selected_model_name]['auc']:.4f}")


print("Training on full dataset...")
selected_model.fit(scaler.transform(X_train_imputed), y_train)


print("Making predictions...")
test_pred_proba = selected_model.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= 0.5).astype(int)


submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('submission.csv', index=False)
print(f"Submission saved! Shape: {submission.shape}")


print("\nSample predictions:")
print(submission.head(10))

if hasattr(selected_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X_train_imputed.columns,
        'importance': selected_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 important features:")
    print(feature_importance.head(10))


