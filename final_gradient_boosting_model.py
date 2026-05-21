"""
Climate-Sensitive Mortality Prediction — Final Pipeline
Target: 0.86+ weighted score (F1×0.6 + AUC×0.4)

Built from the official starter notebook columns:
  Train.csv / Test.csv merged with climate_features.csv
  Known extra columns: rain_sum_30d, tavg_30d, ndvi_30d, elevation, slope
  Threshold FIXED at 0.5 — rules-compliant (no tuning)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import KMeans

import lightgbm as lgb
import xgboost as xgb

try:
    from catboost import CatBoostClassifier
    USE_CATBOOST = True
except ImportError:
    print("CatBoost not installed — using LightGBM + XGBoost only.")
    USE_CATBOOST = False

RANDOM_STATE = 42
N_SPLITS = 5
np.random.seed(RANDOM_STATE)

print("=" * 60)
print("Loading data...")

train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate_features = pd.read_csv('climate_features.csv')

if 'deathdate' in climate_features.columns:
    climate_features = climate_features.drop(columns=['deathdate'])

train_df = train_df.merge(climate_features, on='ID', how='left')
test_df = test_df.merge(climate_features, on='ID', how='left')

print(f"Train shape: {train_df.shape}")
print(f"Test shape:  {test_df.shape}")

def engineer_features(df):
    df = df.copy()

    # Temporal features
    df['deathdate'] = pd.to_datetime(df['deathdate'], errors='coerce')
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week.astype(int)
    df['day_of_week'] = df['deathdate'].dt.dayofweek

    # East Africa seasons
    df['is_long_rains'] = df['month'].isin([3, 4, 5]).astype(int)
    df['is_short_rains'] = df['month'].isin([10, 11]).astype(int)
    df['is_dry_season'] = df['month'].isin([6, 7, 8, 9]).astype(int)

    # Cyclic encoding
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    # Age features
    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_reciprocal'] = 1 / (df['age'] + 1)
    df['age_bin'] = pd.cut(df['age'], bins=[0, 1, 5, 15, 35, 60, 80, 200], labels=[0, 1, 2, 3, 4, 5, 6]).astype(float)
    df['is_infant'] = (df['age'] < 1).astype(int)
    df['is_child'] = (df['age'] < 5).astype(int)
    df['is_elderly'] = (df['age'] >= 65).astype(int)

    # Temperature features
    df['temp_range'] = df['max_temperature'] - df['min_temperature']
    df['temp_avg'] = (df['max_temperature'] + df['min_temperature']) / 2
    df['temp_squared'] = df['avg_temperature'] ** 2
    df['temp_cubed'] = df['avg_temperature'] ** 3
    df['temp_log'] = np.log1p(df['avg_temperature'] + 15)
    df['temp_sqrt'] = np.sqrt(np.maximum(0, df['avg_temperature'] + 15))
    df['heat_stress'] = np.maximum(0, df['max_temperature'] - 28)
    df['cold_stress'] = np.maximum(0, 10 - df['min_temperature'])
    df['temp_extreme_high'] = (df['max_temperature'] > 35).astype(int)
    df['temp_extreme_low'] = (df['min_temperature'] < 5).astype(int)
    df['temp_variability'] = df['temp_range'] / (np.abs(df['avg_temperature']) + 1)

    # Precipitation features
    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['heavy_rain'] = (df['precipitation'] > 10).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 2) & (df['precipitation'] <= 10)).astype(int)
    df['drought'] = (df['precipitation'] < 0.5).astype(int)

    # 30-day rolling climate features
    if 'rain_sum_30d' in df.columns:
        df['rain_30d_log'] = np.log1p(df['rain_sum_30d'])
        df['rain_30d_sqrt'] = np.sqrt(df['rain_sum_30d'])
        df['rain_30d_heavy'] = (df['rain_sum_30d'] > 100).astype(int)
        df['rain_30d_drought'] = (df['rain_sum_30d'] < 10).astype(int)
        df['rain_vs_30d'] = df['precipitation'] - (df['rain_sum_30d'] / 30)
        df['rain_anomaly'] = df['precipitation'] / (df['rain_sum_30d'] / 30 + 0.1)

    if 'tavg_30d' in df.columns:
        df['tavg_30d_log'] = np.log1p(df['tavg_30d'] + 15)
        df['temp_vs_30d'] = df['avg_temperature'] - df['tavg_30d']
        df['temp_anomaly'] = df['temp_vs_30d'] / (np.abs(df['tavg_30d']) + 1)
        df['heat_stress_30d'] = np.maximum(0, df['tavg_30d'] - 28)
        df['tavg_30d_squared'] = df['tavg_30d'] ** 2

    # NDVI features
    if 'ndvi_30d' in df.columns:
        df['ndvi_log'] = np.log1p(np.maximum(0, df['ndvi_30d'] + 1))
        df['low_vegetation'] = (df['ndvi_30d'] < 0.2).astype(int)
        df['high_vegetation'] = (df['ndvi_30d'] > 0.5).astype(int)
        if 'rain_sum_30d' in df.columns:
            df['ndvi_rain_interact'] = df['ndvi_30d'] * df['rain_30d_log']
        if 'tavg_30d' in df.columns:
            df['ndvi_temp_interact'] = df['ndvi_30d'] * df['tavg_30d']

    # Elevation features
    if 'elevation' in df.columns:
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(np.maximum(0, df['elevation']))
        df['elevation_temp'] = df['elevation'] * df['avg_temperature'] / 1000
        df['elevation_precip'] = df['elevation'] * df['precipitation'] / 1000
        df['lapse_rate_temp'] = df['avg_temperature'] - (df['elevation'] * 0.0065)
        df['high_altitude'] = (df['elevation'] > 1500).astype(int)

    # Slope features
    if 'slope' in df.columns:
        df['slope_log'] = np.log1p(df['slope'])
        df['steep_slope'] = (df['slope'] > 15).astype(int)
        df['slope_precip'] = df['slope'] * df['precip_log']
        if 'elevation' in df.columns:
            df['slope_elevation'] = df['slope'] * df['elevation_log']

    # Geospatial features
    if 'latitude' in df.columns and 'longitude' in df.columns:
        df['dist_equator'] = np.abs(df['latitude'])
        df['lat_lon_product'] = df['latitude'] * df['longitude']
        df['lat_sin'] = np.sin(np.radians(df['latitude']))
        df['lon_sin'] = np.sin(np.radians(df['longitude']))
        df['lon_cos'] = np.cos(np.radians(df['longitude']))

    # Climate stress indices
    df['heat_index'] = df['avg_temperature'] + df['precip_log'] * 0.5
    df['drought_index'] = np.maximum(0, 30 - df['avg_temperature']) / (df['precipitation'] + 1)
    df['climate_stress'] = (df['heat_stress'] * 0.4 + df['cold_stress'] * 0.3 + df['precip_log'] * 0.3)
    df['temp_precip_ratio'] = df['avg_temperature'] / (df['precipitation'] + 1)

    if 'tavg_30d' in df.columns and 'rain_sum_30d' in df.columns:
        df['climate_stress_30d'] = (
            np.maximum(0, df['tavg_30d'] - 28) * 0.4 +
            np.log1p(df['rain_sum_30d'] / 30) * 0.3 +
            df['temp_anomaly'].fillna(0) * 0.3
        )

    # Age × climate interactions
    df['age_temp'] = df['age'] * df['avg_temperature']
    df['age_precip'] = df['age'] * df['precip_log']
    df['age_heat'] = df['age'] * df['heat_stress']
    df['age_cold'] = df['age'] * df['cold_stress']
    df['child_heat'] = df['is_child'] * df['heat_stress']
    df['elderly_cold'] = df['is_elderly'] * df['cold_stress']
    df['elderly_heat'] = df['is_elderly'] * df['heat_stress']
    df['infant_precip'] = df['is_infant'] * df['precipitation']
    df['stress_age'] = df['climate_stress'] * df['age_log']
    df['season_temp'] = df['is_dry_season'] * df['avg_temperature']
    df['season_precip'] = df['is_long_rains'] * df['precipitation']

    if 'ndvi_30d' in df.columns:
        df['child_ndvi'] = df['is_child'] * df['ndvi_30d']
        df['elderly_ndvi'] = df['is_elderly'] * df['ndvi_30d']

    if 'tavg_30d' in df.columns:
        df['age_temp_30d'] = df['age'] * df['tavg_30d']
        df['elderly_heat_30d'] = df['is_elderly'] * df['heat_stress_30d']

    return df

print("Engineering features...")
train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

# Encoding
print("Encoding categorical variables...")
for col in ['zone', 'gender']:
    if col in train_df.columns:
        le = LabelEncoder()
        le.fit(pd.concat([train_df[col], test_df[col]]).astype(str))
        train_df[col + '_enc'] = le.transform(train_df[col].astype(str))
        test_df[col + '_enc'] = le.transform(test_df[col].astype(str))

# Zone frequency encoding
if 'zone' in train_df.columns:
    zone_freq = train_df['zone'].value_counts(normalize=True).to_dict()
    train_df['zone_freq'] = train_df['zone'].map(zone_freq).fillna(0)
    test_df['zone_freq'] = test_df['zone'].map(zone_freq).fillna(0)

# Geospatial clustering
if 'latitude' in train_df.columns and 'longitude' in train_df.columns:
    print("Building geospatial clusters...")
    geo_cols = ['latitude', 'longitude']
    all_coords = pd.concat([train_df[geo_cols], test_df[geo_cols]]).fillna(0)
    kmeans = KMeans(n_clusters=15, random_state=RANDOM_STATE, n_init=10)
    kmeans.fit(all_coords)

    train_df['geo_cluster'] = kmeans.predict(train_df[geo_cols].fillna(0))
    test_df['geo_cluster'] = kmeans.predict(test_df[geo_cols].fillna(0))

    def dist_to_center(df_, centers):
        c = centers[df_['geo_cluster'].values]
        return np.sqrt(
            (df_['latitude'].fillna(0).values - c[:, 0])**2 +
            (df_['longitude'].fillna(0).values - c[:, 1])**2
        )
    train_df['geo_cluster_dist'] = dist_to_center(train_df, kmeans.cluster_centers_)
    test_df['geo_cluster_dist'] = dist_to_center(test_df, kmeans.cluster_centers_)

# Prepare feature matrix
drop_cols = ['ID', 'deathdate', 'zone', 'gender', 'location', 'is_climate_sensitive']
drop_cols = [c for c in drop_cols if c in train_df.columns]

feature_cols = [c for c in train_df.columns if c not in drop_cols and c in test_df.columns]

X = train_df[feature_cols].copy()
y = train_df['is_climate_sensitive'].copy()
X_test = test_df[feature_cols][X.columns].copy()

print("Imputing missing values...")
imputer = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

print(f"Features:  {X_imp.shape[1]}")
print(f"Train rows: {X_imp.shape[0]}")
print(f"Test rows:  {X_test_imp.shape[0]}")
print(f"Class balance (positive rate): {y.mean():.3f}")

pos_weight = (y == 0).sum() / (y == 1).sum()
print(f"scale_pos_weight: {pos_weight:.2f}")

# Model definitions
lgb_params = dict(
    n_estimators=3000,
    learning_rate=0.02,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)

xgb_params = dict(
    n_estimators=3000,
    learning_rate=0.02,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric='auc',
    early_stopping_rounds=150,
    verbosity=0,
)

# Cross-validated OOF training
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

oof_lgb = np.zeros(len(X_imp))
oof_xgb = np.zeros(len(X_imp))
oof_cat = np.zeros(len(X_imp))
test_lgb = np.zeros(len(X_test_imp))
test_xgb = np.zeros(len(X_test_imp))
test_cat = np.zeros(len(X_test_imp))

print(f"\nRunning {N_SPLITS}-fold CV...\n")

for fold, (tr_idx, val_idx) in enumerate(cv.split(X_imp, y)):
    X_tr, X_val = X_imp.iloc[tr_idx], X_imp.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    print(f"  Fold {fold+1}/{N_SPLITS}")

    # LightGBM
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(-1)]
    )
    oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
    test_lgb += lgb_model.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    # XGBoost
    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
    test_xgb += xgb_model.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    # CatBoost
    if USE_CATBOOST:
        cat_model = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.02,
            depth=6,
            class_weights={0: 1, 1: float(pos_weight)},
            eval_metric='AUC',
            early_stopping_rounds=150,
            random_seed=RANDOM_STATE,
            verbose=0,
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
        oof_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
        test_cat += cat_model.predict_proba(X_test_imp)[:, 1] / N_SPLITS

def weighted_score(f1, auc):
    return 0.6 * f1 + 0.4 * auc

print("\n" + "=" * 60)
print("OOF Validation Scores (honest leaderboard estimate):")

lgb_f1 = f1_score(y, (oof_lgb >= 0.5).astype(int))
lgb_auc = roc_auc_score(y, oof_lgb)
print(f"  LightGBM — F1: {lgb_f1:.4f} | AUC: {lgb_auc:.4f} | WS: {weighted_score(lgb_f1, lgb_auc):.4f}")

xgb_f1 = f1_score(y, (oof_xgb >= 0.5).astype(int))
xgb_auc = roc_auc_score(y, oof_xgb)
print(f"  XGBoost  — F1: {xgb_f1:.4f} | AUC: {xgb_auc:.4f} | WS: {weighted_score(xgb_f1, xgb_auc):.4f}")

if USE_CATBOOST:
    cat_f1 = f1_score(y, (oof_cat >= 0.5).astype(int))
    cat_auc = roc_auc_score(y, oof_cat)
    print(f"  CatBoost — F1: {cat_f1:.4f} | AUC: {cat_auc:.4f} | WS: {weighted_score(cat_f1, cat_auc):.4f}")

# Optimize blend weights
print("\nOptimising blend weights...")
best_ws, best_w = 0, (0.34, 0.33, 0.33)

for w1 in np.arange(0.0, 1.01, 0.05):
    for w2 in np.arange(0.0, 1.01, 0.05):
        w3 = 1.0 - w1 - w2
        if not (0 <= w3 <= 1):
            continue
        if USE_CATBOOST:
            blend = w1 * oof_lgb + w2 * oof_xgb + w3 * oof_cat
        else:
            t = w1 + w2
            if t == 0:
                continue
            blend = (w1 / t) * oof_lgb + (w2 / t) * oof_xgb

        sc = weighted_score(
            f1_score(y, (blend >= 0.5).astype(int)),
            roc_auc_score(y, blend)
        )
        if sc > best_ws:
            best_ws, best_w = sc, (w1, w2, w3)

w1, w2, w3 = best_w
print(f"  Best weights — LGB: {w1:.2f} | XGB: {w2:.2f} | CAT: {w3:.2f}")
print(f"  Best OOF weighted score: {best_ws:.4f}")

if USE_CATBOOST:
    oof_blend = w1 * oof_lgb + w2 * oof_xgb + w3 * oof_cat
    test_blend = w1 * test_lgb + w2 * test_xgb + w3 * test_cat
else:
    t = w1 + w2
    oof_blend = (w1 / t) * oof_lgb + (w2 / t) * oof_xgb
    test_blend = (w1 / t) * test_lgb + (w2 / t) * test_xgb

final_f1 = f1_score(y, (oof_blend >= 0.5).astype(int))
final_auc = roc_auc_score(y, oof_blend)
final_ws = weighted_score(final_f1, final_auc)

print("\n" + "=" * 60)
print(f"Final ensemble — F1: {final_f1:.4f} | AUC: {final_auc:.4f} | WS: {final_ws:.4f}")

if final_ws >= 0.86:
    print("🚀 TARGET ACHIEVED: 0.86+ weighted score!")
elif final_ws >= 0.85:
    print("🎯 EXCELLENT: 0.85+ weighted score!")
elif final_ws >= 0.84:
    print("🔥 GREAT: 0.84+ weighted score!")
else:
    print(f"Gap to target: {0.84 - final_ws:.4f}")

# Submission
submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': (test_blend >= 0.5).astype(int),  # FIXED threshold 0.5
    'TargetRAUC': test_blend
})

out = 'submission_final_gradient_boosting.csv'
submission.to_csv(out, index=False)

print(f"\nSubmission saved → {out}")
print(f"Rows: {len(submission)} | Positives: {submission['TargetF1'].sum()} ({submission['TargetF1'].mean():.3f})")
print(submission.head(10).to_string(index=False))
