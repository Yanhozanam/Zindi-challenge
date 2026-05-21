import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Climate features shape: {climate_features.shape}")

climate_features = climate_features.drop(columns=['deathdate'])

train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

def preprocess_features(df, is_train=True):
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    
    df['age_squared'] = df['age'] ** 2
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_cubed'] = df['age'] ** 3
    
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_extreme'] = ((df['max_temperature'] > 30) | (df['min_temperature'] < 10)).astype(int)
    
    df['heavy_rain'] = (df['precipitation'] > 5).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 1) & (df['precipitation'] <= 5)).astype(int)
    
    df['age_temp_interaction'] = df['age'] * df['avg_temperature']
    df['age_precip_interaction'] = df['age'] * df['precipitation']
    df['temp_precip_interaction'] = df['avg_temperature'] * df['precipitation']
    
    df['climate_stress'] = (
        np.maximum(0, (df['max_temperature'] - 25) / 10) +
        df['precipitation'] / 3 +
        (df['temp_range'] / 15)
    )
    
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

print("Preprocessing features...")
X_train_full, le_zone, le_gender = preprocess_features(train_df, is_train=True)
X_test, _, _ = preprocess_features(test_df, is_train=False)

y_train = X_train_full['is_climate_sensitive']
X_train = X_train_full.drop('is_climate_sensitive', axis=1)

print("Handling missing values...")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

print(f"Final train shape: {X_train_imputed.shape}")
print(f"Final test shape: {X_test_imputed.shape}")

print("Selecting best features...")
selector = SelectKBest(score_func=f_classif, k=35)
X_train_selected = selector.fit_transform(X_train_imputed, y_train)
X_test_selected = selector.transform(X_test_imputed)

selected_features = X_train.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features")

X_train_df = pd.DataFrame(X_train_selected, columns=selected_features)
X_test_df = pd.DataFrame(X_test_selected, columns=selected_features)


X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_df, y_train, test_size=0.15, random_state=42, stratify=y_train
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_val_scaled = scaler.transform(X_val_split)
X_test_scaled = scaler.transform(X_test_df)

print("Training Gradient Boosting...")

gb_model = GradientBoostingClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42
)

gb_model.fit(X_train_scaled, y_train_split)

y_pred = gb_model.predict(X_val_scaled)
y_pred_proba = gb_model.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"F1-Score: {f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")

thresholds = np.arange(0.3, 0.7, 0.05)
best_threshold = 0.5
best_f1 = f1

for threshold in thresholds:
    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
    f1_thresh = f1_score(y_val_split, y_pred_thresh)
    if f1_thresh > best_f1:
        best_f1 = f1_thresh
        best_threshold = threshold

print(f"Best threshold: {best_threshold:.2f} with F1: {best_f1:.4f}")

print("Training on full dataset...")
gb_model.fit(scaler.transform(X_train_df), y_train)

print("Making predictions...")
test_pred_proba = gb_model.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= best_threshold).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('submission_optimized.csv', index=False)
print(f"Submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))

if hasattr(gb_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': selected_features,
        'importance': gb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 important features:")
    print(feature_importance.head(15))
