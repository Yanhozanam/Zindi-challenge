import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler, PowerTransformer, QuantileTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, SelectFromModel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier

print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

climate_features = climate_features.drop(columns=['deathdate'])
train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

def extreme_preprocess(df, is_train=True):
    df = df.copy()
    
    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week
    df['season'] = df['month'].apply(lambda x: 0 if x in [12,1,2] else 1 if x in [3,4,5] else 2 if x in [6,7,8] else 3)
    df['day_of_week'] = df['deathdate'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Extreme age engineering
    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_quartic'] = df['age'] ** 4
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_cbrt'] = np.cbrt(df['age'])
    df['age_reciprocal'] = 1 / (df['age'] + 1)
    df['age_exp'] = np.exp(df['age'] / 25)
    df['age_binned'] = pd.cut(df['age'], bins=8, labels=False)
    df['age_sin'] = np.sin(2 * np.pi * df['age'] / 365)
    df['age_cos'] = np.cos(2 * np.pi * df['age'] / 365)
    
    # Extreme temperature features
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_extreme_high'] = (df['max_temperature'] > 38).astype(int)
    df['temp_extreme_low'] = (df['min_temperature'] < 2).astype(int)
    df['temp_extreme'] = ((df['max_temperature'] > 35) | (df['min_temperature'] < 5)).astype(int)
    df['temp_stress'] = np.maximum(0, (df['max_temperature'] - 25) / 8)
    df['temp_variance'] = df['temp_range'] ** 2
    df['temp_squared'] = df['avg_temperature'] ** 2
    df['temp_cubed'] = df['avg_temperature'] ** 3
    df['temp_quartic'] = df['avg_temperature'] ** 4
    df['temp_log'] = np.log1p(df['avg_temperature'] + 10)
    df['temp_sqrt'] = np.sqrt(df['avg_temperature'] + 10)
    df['temp_normalized'] = (df['avg_temperature'] - df['avg_temperature'].mean()) / df['avg_temperature'].std()
    df['temp_zscore'] = (df['avg_temperature'] - df['avg_temperature'].mean()) / df['avg_temperature'].std()
    
    # Extreme precipitation features
    df['heavy_rain'] = (df['precipitation'] > 15).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 3) & (df['precipitation'] <= 15)).astype(int)
    df['light_rain'] = ((df['precipitation'] > 0) & (df['precipitation'] <= 3)).astype(int)
    df['no_rain'] = (df['precipitation'] <= 0).astype(int)
    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['precip_cubed'] = df['precipitation'] ** 3
    df['precip_quartic'] = df['precipitation'] ** 4
    df['precip_cbrt'] = np.cbrt(df['precipitation'])
    df['precip_normalized'] = (df['precipitation'] - df['precipitation'].mean()) / df['precipitation'].std()
    
    # Extreme interactions
    df['age_temp_interaction'] = df['age'] * df['avg_temperature']
    df['age_precip_interaction'] = df['age'] * df['precipitation']
    df['temp_precip_interaction'] = df['avg_temperature'] * df['precipitation']
    df['age_temp_squared'] = df['age'] * df['temp_range']
    df['temp_precip_squared'] = df['temp_range'] * df['precipitation']
    df['age_precip_squared'] = df['age'] * df['precip_squared']
    df['temp_precip_cubed'] = df['temp_range'] * df['precip_cubed']
    df['age_squared_temp'] = df['age_squared'] * df['avg_temperature']
    df['age_cubed_precip'] = df['age_cubed'] * df['precipitation']
    df['age_quartic_temp'] = df['age_quartic'] * df['avg_temperature']
    df['temp_quartic_precip'] = df['temp_quartic'] * df['precipitation']
    df['age_temp_precip_triple'] = df['age'] * df['avg_temperature'] * df['precipitation']
    
    # Advanced climate indices
    df['climate_stress'] = (
        np.maximum(0, (df['max_temperature'] - 25) / 8) +
        df['precipitation'] / 1.5 +
        (df['temp_range'] / 10)
    )
    df['heat_index'] = df['avg_temperature'] + (df['precipitation'] * 4)
    df['drought_index'] = np.maximum(0, 35 - df['avg_temperature']) + (df['precipitation'] / 3)
    df['comfort_index'] = 100 - abs(df['avg_temperature'] - 22) - (df['precipitation'] / 1.5)
    df['extreme_weather'] = ((df['max_temperature'] > 38) | (df['precipitation'] > 20)).astype(int)
    df['weather_severity'] = df['temp_stress'] + df['precip_squared'] / 8
    df['climate_risk'] = df['climate_stress'] * df['weather_severity']
    df['temperature_volatility'] = df['temp_range'] / (df['avg_temperature'] + 1)
    df['precipitation_volatility'] = df['precip_squared'] / (df['precipitation'] + 1)
    
    # Extreme elevation features
    if 'elevation' in df.columns:
        df['elevation_temp'] = df['elevation'] * df['avg_temperature']
        df['elevation_precip'] = df['elevation'] * df['precipitation']
        df['elevation_squared'] = df['elevation'] ** 2
        df['elevation_cubed'] = df['elevation'] ** 3
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(df['elevation'])
        df['elevation_age_interaction'] = df['elevation'] * df['age']
        df['elevation_temp_interaction'] = df['elevation'] * df['temp_range']
        df['elevation_climate_stress'] = df['elevation'] * df['climate_stress']
        df['elevation_weather_severity'] = df['elevation'] * df['weather_severity']
        df['elevation_quartic'] = df['elevation'] ** 4
    
    # Encoding
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender

print("Extreme preprocessing...")
X_train_full, le_zone, le_gender = extreme_preprocess(train_df, is_train=True)
X_test, _, _ = extreme_preprocess(test_df, is_train=False)

y_train = X_train_full['is_climate_sensitive']
X_train = X_train_full.drop('is_climate_sensitive', axis=1)

print("Advanced missing value handling...")
knn_imputer = KNNImputer(n_neighbors=5)
X_train_imputed = pd.DataFrame(knn_imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(knn_imputer.transform(X_test), columns=X_test.columns)

print(f"Final train shape: {X_train_imputed.shape}")
print(f"Final test shape: {X_test_imputed.shape}")

# Extreme feature selection
print("Extreme feature selection...")
selector = SelectKBest(score_func=mutual_info_classif, k=60)
X_train_selected = selector.fit_transform(X_train_imputed, y_train)
X_test_selected = selector.transform(X_test_imputed)

selected_features = X_train.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features")

X_train_df = pd.DataFrame(X_train_selected, columns=selected_features)
X_test_df = pd.DataFrame(X_test_selected, columns=selected_features)

# Multiple transformations
print("Applying multiple transformations...")
power_transformer = PowerTransformer(method='yeo-johnson')
quantile_transformer = QuantileTransformer(output_distribution='normal', random_state=42)

X_train_power = power_transformer.fit_transform(X_train_df)
X_test_power = power_transformer.transform(X_test_df)

X_train_quantile = quantile_transformer.fit_transform(X_train_df)
X_test_quantile = quantile_transformer.transform(X_test_df)

# Combine transformed features
X_train_combined = np.hstack([X_train_power, X_train_quantile])
X_test_combined = np.hstack([X_test_power, X_test_quantile])

# Train/validation split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_combined, y_train, test_size=0.03, random_state=42, stratify=y_train
)

# Extreme scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_val_scaled = scaler.transform(X_val_split)
X_test_scaled = scaler.transform(X_test_combined)

print("Training extreme models...")

# Extreme models
rf = RandomForestClassifier(
    n_estimators=1000,
    max_depth=25,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

gb = GradientBoostingClassifier(
    n_estimators=800,
    learning_rate=0.02,
    max_depth=8,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=0.85,
    max_features='sqrt',
    random_state=42
)

et = ExtraTreesClassifier(
    n_estimators=800,
    max_depth=25,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

lr = LogisticRegression(
    C=0.005,
    penalty='l2',
    solver='saga',
    max_iter=3000,
    random_state=42,
    class_weight='balanced'
)

mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate='adaptive',
    max_iter=1000,
    random_state=42
)

# Extreme ensemble
ensemble = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('et', et), ('lr', lr), ('mlp', mlp)],
    voting='soft',
    weights=[2, 3, 2, 1, 1]
)

print("Training extreme ensemble...")
ensemble.fit(X_train_scaled, y_train_split)

y_pred = ensemble.predict(X_val_scaled)
y_pred_proba = ensemble.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"Extreme Ensemble F1-Score: {f1:.4f}")
print(f"Extreme Ensemble ROC-AUC: {auc:.4f}")

# Extreme threshold optimization
print("Extreme threshold optimization...")
thresholds = np.arange(0.15, 0.85, 0.005)
best_threshold = 0.5
best_f1 = f1

for threshold in thresholds:
    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
    f1_thresh = f1_score(y_val_split, y_pred_thresh)
    if f1_thresh > best_f1:
        best_f1 = f1_thresh
        best_threshold = threshold

print(f"Extreme best threshold: {best_threshold:.3f} with F1: {best_f1:.4f}")

if best_f1 >= 0.86:
    print("🚀 EXTREME TARGET ACHIEVED! 0.86+ F1!")
elif best_f1 >= 0.85:
    print("🎯 EXCELLENT! 0.85+ F1!")
elif best_f1 >= 0.84:
    print("🔥 AMAZING! 0.84+ F1!")
elif best_f1 >= 0.83:
    print("💪 GREAT! 0.83+ F1!")
else:
    print(f"Current: {best_f1:.4f}, Target: 0.84")

# Train on full dataset
print("Training on full dataset...")
ensemble.fit(scaler.transform(X_train_combined), y_train)

print("Making extreme predictions...")
test_pred_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= best_threshold).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('extreme_submission.csv', index=False)
print(f"Extreme submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))
