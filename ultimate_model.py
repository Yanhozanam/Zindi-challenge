import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler, PowerTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

climate_features = climate_features.drop(columns=['deathdate'])
train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

def ultimate_preprocess(df, is_train=True):
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week
    df['season'] = df['month'].apply(lambda x: 0 if x in [12,1,2] else 1 if x in [3,4,5] else 2 if x in [6,7,8] else 3)
    
    # Extreme age engineering
    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_reciprocal'] = 1 / (df['age'] + 1)
    df['age_exp'] = np.exp(df['age'] / 10)
    df['age_binned'] = pd.cut(df['age'], bins=5, labels=False)
    
    # Advanced temperature features
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_extreme_high'] = (df['max_temperature'] > 35).astype(int)
    df['temp_extreme_low'] = (df['min_temperature'] < 5).astype(int)
    df['temp_extreme'] = ((df['max_temperature'] > 32) | (df['min_temperature'] < 8)).astype(int)
    df['temp_stress'] = np.maximum(0, (df['max_temperature'] - 25) / 10)
    df['temp_variance'] = df['temp_range'] ** 2
    df['temp_normalized'] = (df['avg_temperature'] - df['avg_temperature'].mean()) / df['avg_temperature'].std()
    
    # Extreme precipitation features
    df['heavy_rain'] = (df['precipitation'] > 10).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 2) & (df['precipitation'] <= 10)).astype(int)
    df['light_rain'] = (df['precipitation'] > 0) & (df['precipitation'] <= 2).astype(int)
    df['no_rain'] = (df['precipitation'] <= 0).astype(int)
    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['precip_cubed'] = df['precipitation'] ** 3
    
    # Extreme interactions
    df['age_temp_interaction'] = df['age'] * df['avg_temperature']
    df['age_precip_interaction'] = df['age'] * df['precipitation']
    df['temp_precip_interaction'] = df['avg_temperature'] * df['precipitation']
    df['age_temp_squared'] = df['age'] * df['temp_range']
    df['temp_precip_squared'] = df['temp_range'] * df['precipitation']
    df['age_precip_squared'] = df['age'] * df['precip_squared']
    df['temp_precip_cubed'] = df['temp_range'] * df['precip_cubed']
    
    # Advanced climate indices
    df['climate_stress'] = (
        np.maximum(0, (df['max_temperature'] - 25) / 10) +
        df['precipitation'] / 2 +
        (df['temp_range'] / 12)
    )
    df['heat_index'] = df['avg_temperature'] + (df['precipitation'] * 3)
    df['drought_index'] = np.maximum(0, 32 - df['avg_temperature']) + (df['precipitation'] / 4)
    df['comfort_index'] = 100 - abs(df['avg_temperature'] - 22) - (df['precipitation'] / 2)
    df['extreme_weather'] = ((df['max_temperature'] > 35) | (df['precipitation'] > 15)).astype(int)
    
    # Elevation extreme features
    if 'elevation' in df.columns:
        df['elevation_temp'] = df['elevation'] * df['avg_temperature']
        df['elevation_precip'] = df['elevation'] * df['precipitation']
        df['elevation_squared'] = df['elevation'] ** 2
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(df['elevation'])
        df['elevation_age_interaction'] = df['elevation'] * df['age']
        df['elevation_temp_interaction'] = df['elevation'] * df['temp_range']
    
    # Polynomial features for key variables
    df['age_poly2'] = df['age'] ** 2
    df['age_poly3'] = df['age'] ** 3
    df['temp_poly2'] = df['avg_temperature'] ** 2
    df['temp_poly3'] = df['avg_temperature'] ** 3
    df['precip_poly2'] = df['precipitation'] ** 2
    df['precip_poly3'] = df['precipitation'] ** 3
    
    # Encoding
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender

print("Ultimate preprocessing...")
X_train_full, le_zone, le_gender = ultimate_preprocess(train_df, is_train=True)
X_test, _, _ = ultimate_preprocess(test_df, is_train=False)

y_train = X_train_full['is_climate_sensitive']
X_train = X_train_full.drop('is_climate_sensitive', axis=1)

print("Handling missing values...")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

print(f"Final train shape: {X_train_imputed.shape}")
print(f"Final test shape: {X_test_imputed.shape}")

# Ultimate feature selection
print("Ultimate feature selection...")
selector = SelectKBest(score_func=mutual_info_classif, k=45)
X_train_selected = selector.fit_transform(X_train_imputed, y_train)
X_test_selected = selector.transform(X_test_imputed)

selected_features = X_train.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features")

X_train_df = pd.DataFrame(X_train_selected, columns=selected_features)
X_test_df = pd.DataFrame(X_test_selected, columns=selected_features)

# Power transformation
power_transformer = PowerTransformer(method='yeo-johnson')
X_train_power = power_transformer.fit_transform(X_train_df)
X_test_power = power_transformer.transform(X_test_df)

# Train/validation split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_power, y_train, test_size=0.08, random_state=42, stratify=y_train
)

# Ultimate scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_val_scaled = scaler.transform(X_val_split)
X_test_scaled = scaler.transform(X_test_power)

print("Ultimate hyperparameter tuning...")
# Ultimate hyperparameter grid
param_grid = {
    'C': [0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2', 'elasticnet'],
    'solver': ['saga', 'liblinear'],
    'class_weight': ['balanced', None],
    'max_iter': [2000, 3000],
    'tol': [1e-4, 1e-5]
}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    LogisticRegression(random_state=42),
    param_grid,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train_scaled, y_train_split)
best_lr = grid_search.best_estimator_

print(f"Best params: {grid_search.best_params_}")

y_pred = best_lr.predict(X_val_scaled)
y_pred_proba = best_lr.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"Base F1-Score: {f1:.4f}")
print(f"Base ROC-AUC: {auc:.4f}")

# Ultra threshold optimization
print("Ultra threshold optimization...")
thresholds = np.arange(0.15, 0.85, 0.005)
best_threshold = 0.5
best_f1 = f1

for threshold in thresholds:
    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
    f1_thresh = f1_score(y_val_split, y_pred_thresh)
    if f1_thresh > best_f1:
        best_f1 = f1_thresh
        best_threshold = threshold

print(f"Ultra best threshold: {best_threshold:.3f} with F1: {best_f1:.4f}")

if best_f1 >= 0.86:
    print("🚀 ULTRA TARGET ACHIEVED! 0.86+ F1!")
elif best_f1 >= 0.85:
    print("🎯 EXCELLENT! 0.85+ F1!")
elif best_f1 >= 0.84:
    print("🔥 GREAT! 0.84+ F1!")
else:
    print(f"Current: {best_f1:.4f}, Target: 0.86")

# Ultimate ensemble
print("Building ultimate ensemble...")
calibrated_lr = CalibratedClassifierCV(best_lr, method='isotonic', cv=5)

# Train on full dataset
print("Training on full dataset...")
calibrated_lr.fit(scaler.transform(X_train_power), y_train)

print("Making ultra predictions...")
test_pred_proba = calibrated_lr.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= best_threshold).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('ultimate_submission.csv', index=False)
print(f"Ultimate submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))
