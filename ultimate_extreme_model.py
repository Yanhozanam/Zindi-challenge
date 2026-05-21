import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler, PowerTransformer, QuantileTransformer, MinMaxScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE, SelectFromModel, VarianceThreshold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA, FastICA
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

print("Loading data...")
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

climate_features = climate_features.drop(columns=['deathdate'])
train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

def ultimate_extreme_preprocess(df, is_train=True):
    df = df.copy()

    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week
    df['season'] = df['month'].apply(lambda x: 0 if x in [12,1,2] else 1 if x in [3,4,5] else 2 if x in [6,7,8] else 3)
    df['day_of_week'] = df['deathdate'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['day_of_month'] = df['deathdate'].dt.day
    df['is_month_start'] = (df['day_of_month'] <= 5).astype(int)
    df['is_month_end'] = (df['day_of_month'] >= 25).astype(int)
    
    # Ultimate age engineering
    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_quartic'] = df['age'] ** 4
    df['age_quintic'] = df['age'] ** 5
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_cbrt'] = np.cbrt(df['age'])
    df['age_reciprocal'] = 1 / (df['age'] + 1)
    df['age_exp'] = np.exp(df['age'] / 30)
    df['age_exp2'] = np.exp(df['age'] / 50)
    df['age_binned'] = pd.cut(df['age'], bins=10, labels=False)
    df['age_sin'] = np.sin(2 * np.pi * df['age'] / 365)
    df['age_cos'] = np.cos(2 * np.pi * df['age'] / 365)
    df['age_tan'] = np.tan(df['age'] / 100)
    df['age_sinh'] = np.sinh(df['age'] / 50)
    df['age_cosh'] = np.cosh(df['age'] / 100)
    
    # Ultimate temperature features
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_extreme_high'] = (df['max_temperature'] > 40).astype(int)
    df['temp_extreme_low'] = (df['min_temperature'] < 0).astype(int)
    df['temp_extreme'] = ((df['max_temperature'] > 38) | (df['min_temperature'] < 2)).astype(int)
    df['temp_stress'] = np.maximum(0, (df['max_temperature'] - 25) / 5)
    df['temp_variance'] = df['temp_range'] ** 2
    df['temp_squared'] = df['avg_temperature'] ** 2
    df['temp_cubed'] = df['avg_temperature'] ** 3
    df['temp_quartic'] = df['avg_temperature'] ** 4
    df['temp_quintic'] = df['avg_temperature'] ** 5
    df['temp_log'] = np.log1p(df['avg_temperature'] + 15)
    df['temp_sqrt'] = np.sqrt(df['avg_temperature'] + 15)
    df['temp_cbrt'] = np.cbrt(df['avg_temperature'] + 15)
    df['temp_normalized'] = (df['avg_temperature'] - df['avg_temperature'].mean()) / df['avg_temperature'].std()
    df['temp_zscore'] = (df['avg_temperature'] - df['avg_temperature'].mean()) / df['avg_temperature'].std()
    df['temp_sin'] = np.sin(df['avg_temperature'] * np.pi / 180)
    df['temp_cos'] = np.cos(df['avg_temperature'] * np.pi / 180)
    
    # Ultimate precipitation features
    df['heavy_rain'] = (df['precipitation'] > 20).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 5) & (df['precipitation'] <= 20)).astype(int)
    df['light_rain'] = ((df['precipitation'] > 0) & (df['precipitation'] <= 5)).astype(int)
    df['no_rain'] = (df['precipitation'] <= 0).astype(int)
    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['precip_cubed'] = df['precipitation'] ** 3
    df['precip_quartic'] = df['precipitation'] ** 4
    df['precip_quintic'] = df['precipitation'] ** 5
    df['precip_cbrt'] = np.cbrt(df['precipitation'])
    df['precip_normalized'] = (df['precipitation'] - df['precipitation'].mean()) / df['precipitation'].std()
    df['precip_zscore'] = (df['precipitation'] - df['precipitation'].mean()) / df['precipitation'].std()
    df['precip_sin'] = np.sin(df['precipitation'] * np.pi / 10)
    df['precip_cos'] = np.cos(df['precipitation'] * np.pi / 10)
    
    # Ultimate interactions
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
    df['age_squared_temp_squared'] = df['age_squared'] * df['temp_squared']
    df['age_cubed_precip_cubed'] = df['age_cubed'] * df['precip_cubed']
    df['age_temp_ratio'] = df['age'] / (df['avg_temperature'] + 1)
    df['temp_precip_ratio'] = df['avg_temperature'] / (df['precipitation'] + 1)
    df['age_precip_ratio'] = df['age'] / (df['precipitation'] + 1)
    
    # Ultimate climate indices
    df['climate_stress'] = (
        np.maximum(0, (df['max_temperature'] - 25) / 5) +
        df['precipitation'] / 1 +
        (df['temp_range'] / 8)
    )
    df['heat_index'] = df['avg_temperature'] + (df['precipitation'] * 5)
    df['drought_index'] = np.maximum(0, 40 - df['avg_temperature']) + (df['precipitation'] / 2)
    df['comfort_index'] = 100 - abs(df['avg_temperature'] - 22) - (df['precipitation'] / 1)
    df['extreme_weather'] = ((df['max_temperature'] > 40) | (df['precipitation'] > 25)).astype(int)
    df['weather_severity'] = df['temp_stress'] + df['precip_squared'] / 5
    df['climate_risk'] = df['climate_stress'] * df['weather_severity']
    df['temperature_volatility'] = df['temp_range'] / (df['avg_temperature'] + 1)
    df['precipitation_volatility'] = df['precip_squared'] / (df['precipitation'] + 1)
    df['climate_momentum'] = df['climate_stress'] * df['temperature_volatility']
    df['weather_acceleration'] = df['weather_severity'] * df['precipitation_volatility']
    
    # Ultimate elevation features
    if 'elevation' in df.columns:
        df['elevation_temp'] = df['elevation'] * df['avg_temperature']
        df['elevation_precip'] = df['elevation'] * df['precipitation']
        df['elevation_squared'] = df['elevation'] ** 2
        df['elevation_cubed'] = df['elevation'] ** 3
        df['elevation_quartic'] = df['elevation'] ** 4
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(df['elevation'])
        df['elevation_cbrt'] = np.cbrt(df['elevation'])
        df['elevation_age_interaction'] = df['elevation'] * df['age']
        df['elevation_temp_interaction'] = df['elevation'] * df['temp_range']
        df['elevation_climate_stress'] = df['elevation'] * df['climate_stress']
        df['elevation_weather_severity'] = df['elevation'] * df['weather_severity']
        df['elevation_quartic'] = df['elevation'] ** 4
        df['elevation_climate_risk'] = df['elevation'] * df['climate_risk']
        df['elevation_temperature_volatility'] = df['elevation'] * df['temperature_volatility']
    
    # Encoding
    le_zone = LabelEncoder()
    le_gender = LabelEncoder()
    
    df['zone_encoded'] = le_zone.fit_transform(df['zone'])
    df['gender_encoded'] = le_gender.fit_transform(df['gender'])
    
    columns_to_drop = ['ID', 'deathdate', 'zone', 'gender', 'location', 'latitude', 'longitude']
    df = df.drop(columns=columns_to_drop)
    
    return df, le_zone, le_gender

print("Ultimate extreme preprocessing...")
X_train_full, le_zone, le_gender = ultimate_extreme_preprocess(train_df, is_train=True)
X_test, _, _ = ultimate_extreme_preprocess(test_df, is_train=False)

y_train = X_train_full['is_climate_sensitive']
X_train = X_train_full.drop('is_climate_sensitive', axis=1)

print("Advanced missing value handling...")
knn_imputer = KNNImputer(n_neighbors=3)
X_train_imputed = pd.DataFrame(knn_imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(knn_imputer.transform(X_test), columns=X_test.columns)

print(f"Final train shape: {X_train_imputed.shape}")
print(f"Final test shape: {X_test_imputed.shape}")

# Remove low variance features
print("Removing low variance features...")
variance_selector = VarianceThreshold(threshold=0.01)
X_train_variance = variance_selector.fit_transform(X_train_imputed)
X_test_variance = variance_selector.transform(X_test_imputed)

variance_features = X_train.columns[variance_selector.get_support()]
print(f"Features after variance threshold: {len(variance_features)}")

X_train_df = pd.DataFrame(X_train_variance, columns=variance_features)
X_test_df = pd.DataFrame(X_test_variance, columns=variance_features)

# Ultimate feature selection
print("Ultimate feature selection...")
selector = SelectKBest(score_func=mutual_info_classif, k=80)
X_train_selected = selector.fit_transform(X_train_df, y_train)
X_test_selected = selector.transform(X_test_df)

selected_features = X_train_df.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features")

X_train_final = pd.DataFrame(X_train_selected, columns=selected_features)
X_test_final = pd.DataFrame(X_test_selected, columns=selected_features)

# Multiple transformations
print("Applying multiple transformations...")
power_transformer = PowerTransformer(method='yeo-johnson')
quantile_transformer = QuantileTransformer(output_distribution='normal', random_state=42)
minmax_transformer = MinMaxScaler()

X_train_power = power_transformer.fit_transform(X_train_final)
X_test_power = power_transformer.transform(X_test_final)

X_train_quantile = quantile_transformer.fit_transform(X_train_final)
X_test_quantile = quantile_transformer.transform(X_test_final)

X_train_minmax = minmax_transformer.fit_transform(X_train_final)
X_test_minmax = minmax_transformer.transform(X_test_final)

# Combine all transformations
X_train_combined = np.hstack([X_train_power, X_train_quantile, X_train_minmax])
X_test_combined = np.hstack([X_test_power, X_test_quantile, X_test_minmax])

# PCA for dimensionality reduction
print("Applying PCA...")
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_combined)
X_test_pca = pca.transform(X_test_combined)

print(f"Features after PCA: {X_train_pca.shape[1]}")

# Train/validation split
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train_pca, y_train, test_size=0.02, random_state=42, stratify=y_train
)

# Ultimate scaling
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_split)
X_val_scaled = scaler.transform(X_val_split)
X_test_scaled = scaler.transform(X_test_pca)

print("Training ultimate extreme models...")

# Ultimate extreme models
rf = RandomForestClassifier(
    n_estimators=1500,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

gb = GradientBoostingClassifier(
    n_estimators=1000,
    learning_rate=0.015,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=0.9,
    max_features='sqrt',
    random_state=42
)

et = ExtraTreesClassifier(
    n_estimators=1200,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

ada = AdaBoostClassifier(
    n_estimators=500,
    learning_rate=0.05,
    random_state=42
)

lr = LogisticRegression(
    C=0.001,
    penalty='l2',
    solver='saga',
    max_iter=4000,
    random_state=42,
    class_weight='balanced'
)

ridge = RidgeClassifier(
    alpha=1.0,
    random_state=42
)

sgd = SGDClassifier(
    loss='log_loss',
    penalty='l2',
    alpha=0.0001,
    learning_rate='adaptive',
    eta0=0.01,
    random_state=42
)

mlp = MLPClassifier(
    hidden_layer_sizes=(200, 100, 50),
    activation='relu',
    solver='adam',
    alpha=0.0001,
    learning_rate='adaptive',
    max_iter=2000,
    random_state=42
)

# Ultimate extreme ensemble
ensemble = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('et', et), ('ada', ada), ('lr', lr), ('sgd', sgd), ('mlp', mlp)],
    voting='soft',
    weights=[3, 4, 3, 2, 1, 1, 2]
)

print("Training ultimate extreme ensemble...")
ensemble.fit(X_train_scaled, y_train_split)

y_pred = ensemble.predict(X_val_scaled)
y_pred_proba = ensemble.predict_proba(X_val_scaled)[:, 1]

f1 = f1_score(y_val_split, y_pred)
auc = roc_auc_score(y_val_split, y_pred_proba)

print(f"Ultimate Extreme Ensemble F1-Score: {f1:.4f}")
print(f"Ultimate Extreme Ensemble ROC-AUC: {auc:.4f}")

# Ultimate extreme threshold optimization
print("Ultimate extreme threshold optimization...")
thresholds = np.arange(0.1, 0.9, 0.002)
best_threshold = 0.5
best_f1 = f1

for threshold in thresholds:
    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
    f1_thresh = f1_score(y_val_split, y_pred_thresh)
    if f1_thresh > best_f1:
        best_f1 = f1_thresh
        best_threshold = threshold

print(f"Ultimate extreme best threshold: {best_threshold:.3f} with F1: {best_f1:.4f}")

if best_f1 >= 0.86:
    print("🚀🚀 ULTIMATE EXTREME TARGET ACHIEVED! 0.86+ F1!")
elif best_f1 >= 0.85:
    print("🎯🎯 EXCELLENT! 0.85+ F1!")
elif best_f1 >= 0.84:
    print("🔥🔥 AMAZING! 0.84+ F1!")
elif best_f1 >= 0.83:
    print("💪💪 GREAT! 0.83+ F1!")
else:
    print(f"Current: {best_f1:.4f}, Target: 0.84")

# Train on full dataset
print("Training on full dataset...")
ensemble.fit(scaler.transform(X_train_pca), y_train)

print("Making ultimate extreme predictions...")
test_pred_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
test_pred_binary = (test_pred_proba >= best_threshold).astype(int)

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': test_pred_binary,
    'TargetRAUC': test_pred_proba
})

submission.to_csv('ultimate_extreme_submission.csv', index=False)
print(f"Ultimate extreme submission saved! Shape: {submission.shape}")

print("\nSample predictions:")
print(submission.head(10))
