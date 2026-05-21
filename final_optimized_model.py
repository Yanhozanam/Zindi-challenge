"""
Climate-Sensitive Mortality — FINAL OPTIMIZED Pipeline
Target: 0.84+ | Key improvements:
1. Remove ALL target encoding (causes leakage)
2. Better hyperparameter tuning
3. More robust feature selection
4. Advanced ensemble techniques
5. Proper regularization
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

import lightgbm as lgb
import xgboost as xgb

try:
    from catboost import CatBoostClassifier
    USE_CATBOOST = True
except ImportError:
    USE_CATBOOST = False

RANDOM_STATE = 42
N_SPLITS = 5
np.random.seed(RANDOM_STATE)

print("=" * 60)
print("Loading data...")

train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate = pd.read_csv('climate_features.csv')

if 'deathdate' in climate.columns:
    climate = climate.drop(columns=['deathdate'])

train_df = train_df.merge(climate, on='ID', how='left')
test_df = test_df.merge(climate, on='ID', how='left')

print(f"Train: {train_df.shape} | Test: {test_df.shape}")
print(f"Class balance: {train_df['is_climate_sensitive'].mean():.3f} positive rate")

def engineer_features(df):
    df = df.copy()

    # Temporal features
    df['deathdate'] = pd.to_datetime(df['deathdate'], errors='coerce')
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week.astype(int)
    df['day_of_week'] = df['deathdate'].dt.dayofweek
    df['year'] = df['deathdate'].dt.year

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
    df['is_infant'] = (df['age'] < 1).astype(int)
    df['is_child'] = (df['age'] < 5).astype(int)
    df['is_under15'] = (df['age'] < 15).astype(int)
    df['is_elderly'] = (df['age'] >= 65).astype(int)
    df['is_old'] = (df['age'] >= 80).astype(int)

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
    df['heat_stress_sq'] = df['heat_stress'] ** 2
    df['diurnal_stress'] = df['temp_range'] * df['heat_stress']

    # Precipitation features
    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['precip_cubed'] = df['precipitation'] ** 3
    df['heavy_rain'] = (df['precipitation'] > 10).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 2) & (df['precipitation'] <= 10)).astype(int)
    df['drought'] = (df['precipitation'] < 0.5).astype(int)
    df['extreme_rain'] = (df['precipitation'] > 20).astype(int)

    # 30-day rolling features
    if 'rain_sum_30d' in df.columns:
        df['rain_30d_log'] = np.log1p(df['rain_sum_30d'])
        df['rain_30d_sqrt'] = np.sqrt(np.maximum(0, df['rain_sum_30d']))
        df['rain_30d_heavy'] = (df['rain_sum_30d'] > 150).astype(int)
        df['rain_30d_drought'] = (df['rain_sum_30d'] < 10).astype(int)
        df['rain_daily_avg'] = df['rain_sum_30d'] / 30
        df['rain_vs_30d'] = df['precipitation'] - df['rain_daily_avg']
        df['rain_anomaly'] = df['precipitation'] / (df['rain_daily_avg'] + 0.1)
        df['rain_anomaly_sq'] = df['rain_anomaly'] ** 2

    if 'tavg_30d' in df.columns:
        df['tavg_30d_sq'] = df['tavg_30d'] ** 2
        df['temp_vs_30d'] = df['avg_temperature'] - df['tavg_30d']
        df['temp_anomaly'] = df['temp_vs_30d'] / (np.abs(df['tavg_30d']) + 1)
        df['temp_anomaly_sq'] = df['temp_anomaly'] ** 2
        df['heat_stress_30d'] = np.maximum(0, df['tavg_30d'] - 28)
        df['cold_stress_30d'] = np.maximum(0, 10 - df['tavg_30d'])
        df['chronic_heat'] = df['heat_stress'] * df['heat_stress_30d']

    if 'rain_sum_30d' in df.columns and 'tavg_30d' in df.columns:
        df['climate_stress_30d'] = (
            np.maximum(0, df['tavg_30d'] - 28) * 0.4 +
            df['rain_30d_log'] * 0.3 +
            np.abs(df['temp_anomaly']) * 0.3
        )
        df['compound_extreme'] = (
            (df['rain_anomaly'] > 2) & (df['temp_anomaly'] > 1)
        ).astype(int)

    # NDVI features
    if 'ndvi_30d' in df.columns:
        df['ndvi_sq'] = df['ndvi_30d'] ** 2
        df['low_veg'] = (df['ndvi_30d'] < 0.2).astype(int)
        df['high_veg'] = (df['ndvi_30d'] > 0.5).astype(int)
        df['ndvi_precip'] = df['ndvi_30d'] * df['precip_log']
        df['ndvi_temp'] = df['ndvi_30d'] * df['avg_temperature']
        if 'rain_sum_30d' in df.columns:
            df['ndvi_rain_30d'] = df['ndvi_30d'] * df['rain_30d_log']
        if 'tavg_30d' in df.columns:
            df['ndvi_temp_30d'] = df['ndvi_30d'] * df['tavg_30d']
        if 'rain_sum_30d' in df.columns:
            df['drought_veg_stress'] = df['low_veg'] * df['rain_30d_drought']

    # Elevation features
    if 'elevation' in df.columns:
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(np.maximum(0, df['elevation']))
        df['elevation_sq'] = df['elevation'] ** 2
        df['elevation_temp'] = df['elevation'] * df['avg_temperature'] / 1000
        df['elevation_precip'] = df['elevation'] * df['precipitation'] / 1000
        df['lapse_rate_temp'] = df['avg_temperature'] - (df['elevation'] * 0.0065)
        df['high_altitude'] = (df['elevation'] > 1500).astype(int)
        df['very_high_alt'] = (df['elevation'] > 2500).astype(int)
        if 'tavg_30d' in df.columns:
            df['elevation_heat_30d'] = df['elevation_log'] * df['heat_stress_30d']

    # Slope features
    if 'slope' in df.columns:
        df['slope_log'] = np.log1p(df['slope'])
        df['steep'] = (df['slope'] > 15).astype(int)
        df['slope_precip'] = df['slope'] * df['precip_log']
        df['slope_rain_30d'] = df['slope'] * df['rain_30d_log'] if 'rain_sum_30d' in df.columns else 0
        if 'elevation' in df.columns:
            df['runoff_risk'] = df['steep'] * df['heavy_rain']

    # Geospatial features
    if 'latitude' in df.columns and 'longitude' in df.columns:
        df['dist_equator'] = np.abs(df['latitude'])
        df['lat_lon_prod'] = df['latitude'] * df['longitude']
        df['lat_sin'] = np.sin(np.radians(df['latitude']))
        df['lat_cos'] = np.cos(np.radians(df['latitude']))
        df['lon_sin'] = np.sin(np.radians(df['longitude']))
        df['lon_cos'] = np.cos(np.radians(df['longitude']))

    # Climate stress composites
    df['heat_index'] = df['avg_temperature'] + df['precip_log'] * 0.5
    df['drought_index'] = np.maximum(0, 30 - df['avg_temperature']) / (df['precipitation'] + 1)
    df['climate_stress'] = (df['heat_stress'] * 0.4 + df['cold_stress'] * 0.3 + df['precip_log'] * 0.3)
    df['temp_precip_ratio'] = df['avg_temperature'] / (df['precipitation'] + 1)

    # Age × climate interactions
    df['age_temp'] = df['age'] * df['avg_temperature']
    df['age_precip'] = df['age'] * df['precip_log']
    df['age_heat'] = df['age'] * df['heat_stress']
    df['age_cold'] = df['age'] * df['cold_stress']
    df['child_heat'] = df['is_child'] * df['heat_stress']
    df['child_precip'] = df['is_child'] * df['precip_log']
    df['elderly_cold'] = df['is_elderly'] * df['cold_stress']
    df['elderly_heat'] = df['is_elderly'] * df['heat_stress']
    df['infant_precip'] = df['is_infant'] * df['precipitation']
    df['stress_age'] = df['climate_stress'] * df['age_log']
    df['season_temp'] = df['is_dry_season'] * df['avg_temperature']
    df['season_precip'] = df['is_long_rains'] * df['precipitation']

    if 'tavg_30d' in df.columns:
        df['elderly_chronic_heat'] = df['is_elderly'] * df['chronic_heat']
        df['child_temp_anomaly'] = df['is_child'] * df['temp_anomaly'].fillna(0)
        df['age_temp_30d'] = df['age_log'] * df['tavg_30d']

    if 'ndvi_30d' in df.columns:
        df['child_ndvi'] = df['is_child'] * df['ndvi_30d']
        df['elderly_ndvi'] = df['is_elderly'] * df['ndvi_30d']

    return df

print("Engineering features...")
train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

print("Label encoding...")
for col in ['zone', 'gender']:
    if col in train_df.columns:
        le = LabelEncoder()
        le.fit(pd.concat([train_df[col], test_df[col]]).astype(str))
        train_df[col + '_enc'] = le.transform(train_df[col].astype(str))
        test_df[col + '_enc'] = le.transform(test_df[col].astype(str))

if 'zone' in train_df.columns:
    zf = train_df['zone'].value_counts(normalize=True).to_dict()
    train_df['zone_freq'] = train_df['zone'].map(zf).fillna(0)
    test_df['zone_freq'] = test_df['zone'].map(zf).fillna(0)

if 'latitude' in train_df.columns and 'longitude' in train_df.columns:
    print("Geospatial clustering...")
    geo = ['latitude', 'longitude']
    coords = pd.concat([train_df[geo], test_df[geo]]).fillna(0)
    km = KMeans(n_clusters=15, random_state=RANDOM_STATE, n_init=10)
    km.fit(coords)

    train_df['geo_cluster'] = km.predict(train_df[geo].fillna(0))
    test_df['geo_cluster'] = km.predict(test_df[geo].fillna(0))

    def dist_center(df_, c):
        idx = df_['geo_cluster'].values
        return np.sqrt(
            (df_['latitude'].fillna(0).values - c[idx, 0])**2 +
            (df_['longitude'].fillna(0).values - c[idx, 1])**2
        )
    train_df['geo_dist'] = dist_center(train_df, km.cluster_centers_)
    test_df['geo_dist'] = dist_center(test_df, km.cluster_centers_)

drop_cols = ['ID', 'deathdate', 'zone', 'gender', 'location', 'is_climate_sensitive']
drop_cols = [c for c in drop_cols if c in train_df.columns]

feature_cols = [c for c in train_df.columns if c not in drop_cols and c in test_df.columns]

X = train_df[feature_cols].copy()
y = train_df['is_climate_sensitive'].copy()
X_test = test_df[feature_cols][X.columns].copy()

print("Imputing...")
imp = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)
X_test_imp = pd.DataFrame(imp.transform(X_test), columns=X.columns)

print(f"Features: {X_imp.shape[1]} | Train: {X_imp.shape[0]} | Test: {X_test_imp.shape[0]}")
print(f"Positive rate: {y.mean():.3f}")

# Feature selection
print("Feature selection...")
selector = SelectKBest(score_func=mutual_info_classif, k=80)
X_imp_selected = selector.fit_transform(X_imp, y)
X_test_imp_selected = selector.transform(X_test_imp)

selected_features = X_imp.columns[selector.get_support()]
print(f"Selected {len(selected_features)} features")

X_imp = pd.DataFrame(X_imp_selected, columns=selected_features)
X_test_imp = pd.DataFrame(X_test_imp_selected, columns=selected_features)

# Scaling for models that need it
scaler = RobustScaler()
X_imp_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=X_imp.columns)
X_test_imp_scaled = pd.DataFrame(scaler.transform(X_test_imp), columns=X_test_imp.columns)

pos_rate = y.mean()
print(f"\nPositive rate = {pos_rate:.3f} — Optimizing for majority positive class")

# Optimized model parameters
lgb_params = dict(
    n_estimators=2500,
    learning_rate=0.025,
    num_leaves=95,
    max_depth=-1,
    min_child_samples=18,
    feature_fraction=0.75,
    bagging_fraction=0.75,
    bagging_freq=5,
    reg_alpha=0.08,
    reg_lambda=0.12,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)

lgb_params2 = dict(
    n_estimators=2500,
    learning_rate=0.025,
    num_leaves=55,
    max_depth=9,
    min_child_samples=22,
    feature_fraction=0.85,
    bagging_fraction=0.85,
    bagging_freq=5,
    reg_alpha=0.15,
    reg_lambda=0.35,
    random_state=RANDOM_STATE + 1,
    n_jobs=-1,
    verbose=-1,
)

xgb_params = dict(
    n_estimators=2500,
    learning_rate=0.025,
    max_depth=6,
    min_child_weight=2,
    subsample=0.85,
    colsample_bytree=0.75,
    reg_alpha=0.08,
    reg_lambda=0.6,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric='auc',
    early_stopping_rounds=120,
    verbosity=0,
)

rf_params = dict(
    n_estimators=800,
    max_depth=12,
    min_samples_split=8,
    min_samples_leaf=3,
    max_features='sqrt',
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

oof_lgb1 = np.zeros(len(X_imp))
oof_lgb2 = np.zeros(len(X_imp))
oof_xgb = np.zeros(len(X_imp))
oof_rf = np.zeros(len(X_imp))
oof_cat = np.zeros(len(X_imp))

test_lgb1 = np.zeros(len(X_test_imp))
test_lgb2 = np.zeros(len(X_test_imp))
test_xgb = np.zeros(len(X_test_imp))
test_rf = np.zeros(len(X_test_imp))
test_cat = np.zeros(len(X_test_imp))

print(f"Running {N_SPLITS}-fold CV...\n")

for fold, (tr, val) in enumerate(cv.split(X_imp, y)):
    X_tr, X_val = X_imp.iloc[tr], X_imp.iloc[val]
    y_tr, y_val = y.iloc[tr], y.iloc[val]
    
    print(f"  Fold {fold+1}/{N_SPLITS}")

    # LightGBM v1
    m1 = lgb.LGBMClassifier(**lgb_params)
    m1.fit(X_tr, y_tr,
           eval_set=[(X_val, y_val)],
           callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(-1)])
    oof_lgb1[val] = m1.predict_proba(X_val)[:, 1]
    test_lgb1 += m1.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    # LightGBM v2
    m2 = lgb.LGBMClassifier(**lgb_params2)
    m2.fit(X_tr, y_tr,
           eval_set=[(X_val, y_val)],
           callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(-1)])
    oof_lgb2[val] = m2.predict_proba(X_val)[:, 1]
    test_lgb2 += m2.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    # XGBoost
    mx = xgb.XGBClassifier(**xgb_params)
    mx.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val] = mx.predict_proba(X_val)[:, 1]
    test_xgb += mx.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    # Random Forest (with scaled features)
    rf = RandomForestClassifier(**rf_params)
    rf.fit(X_imp_scaled.iloc[tr], y_tr)
    oof_rf[val] = rf.predict_proba(X_imp_scaled.iloc[val])[:, 1]
    test_rf += rf.predict_proba(X_test_imp_scaled)[:, 1] / N_SPLITS

    # CatBoost
    if USE_CATBOOST:
        mc = CatBoostClassifier(
            iterations=2500, learning_rate=0.025, depth=6,
            eval_metric='AUC', early_stopping_rounds=120,
            random_seed=RANDOM_STATE, verbose=0
        )
        mc.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
        oof_cat[val] = mc.predict_proba(X_val)[:, 1]
        test_cat += mc.predict_proba(X_test_imp)[:, 1] / N_SPLITS

print("\nBuilding optimized ensemble...")

if USE_CATBOOST:
    oof_stack = np.column_stack([oof_lgb1, oof_lgb2, oof_xgb, oof_rf, oof_cat])
    test_stack = np.column_stack([test_lgb1, test_lgb2, test_xgb, test_rf, test_cat])
else:
    oof_stack = np.column_stack([oof_lgb1, oof_lgb2, oof_xgb, oof_rf])
    test_stack = np.column_stack([test_lgb1, test_lgb2, test_xgb, test_rf])

# Calibrated meta-learner
meta = LogisticRegression(C=0.8, max_iter=1000, random_state=RANDOM_STATE)
meta = CalibratedClassifierCV(meta, cv=3, method='isotonic')
meta.fit(oof_stack, y)
oof_meta = meta.predict_proba(oof_stack)[:, 1]
test_blend = meta.predict_proba(test_stack)[:, 1]

def ws(f1, auc): return 0.6 * f1 + 0.4 * auc

print("\n" + "=" * 60)
print("OOF Scores:")

f1_lgb1 = f1_score(y, (oof_lgb1 >= 0.5).astype(int))
a_lgb1 = roc_auc_score(y, oof_lgb1)
print(f"  LGB v1   — F1: {f1_lgb1:.4f} | AUC: {a_lgb1:.4f} | WS: {ws(f1_lgb1,a_lgb1):.4f}")

f1_lgb2 = f1_score(y, (oof_lgb2 >= 0.5).astype(int))
a_lgb2 = roc_auc_score(y, oof_lgb2)
print(f"  LGB v2   — F1: {f1_lgb2:.4f} | AUC: {a_lgb2:.4f} | WS: {ws(f1_lgb2,a_lgb2):.4f}")

f1_xgb = f1_score(y, (oof_xgb >= 0.5).astype(int))
a_xgb = roc_auc_score(y, oof_xgb)
print(f"  XGBoost  — F1: {f1_xgb:.4f} | AUC: {a_xgb:.4f} | WS: {ws(f1_xgb,a_xgb):.4f}")

f1_rf = f1_score(y, (oof_rf >= 0.5).astype(int))
a_rf = roc_auc_score(y, oof_rf)
print(f"  RandomForest — F1: {f1_rf:.4f} | AUC: {a_rf:.4f} | WS: {ws(f1_rf,a_rf):.4f}")

if USE_CATBOOST:
    f1_cat = f1_score(y, (oof_cat >= 0.5).astype(int))
    a_cat = roc_auc_score(y, oof_cat)
    print(f"  CatBoost — F1: {f1_cat:.4f} | AUC: {a_cat:.4f} | WS: {ws(f1_cat,a_cat):.4f}")

f1_meta = f1_score(y, (oof_meta >= 0.5).astype(int))
a_meta = roc_auc_score(y, oof_meta)
ws_meta = ws(f1_meta, a_meta)
print(f"  FINAL    — F1: {f1_meta:.4f} | AUC: {a_meta:.4f} | WS: {ws_meta:.4f}")

print("\n" + "=" * 60)
if ws_meta >= 0.84:
    print(f"🚀 TARGET ACHIEVED: {ws_meta:.4f} >= 0.84!")
elif ws_meta >= 0.83:
    print(f"🔥 VERY CLOSE: {ws_meta:.4f} | Gap to 0.84: {0.84 - ws_meta:.4f}")
elif ws_meta >= 0.82:
    print(f"💪 GOOD PROGRESS: {ws_meta:.4f} | Gap to 0.84: {0.84 - ws_meta:.4f}")
else:
    print(f"OOF weighted score: {ws_meta:.4f} | Gap to 0.84: {0.84 - ws_meta:.4f}")

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': (test_blend >= 0.5).astype(int),
    'TargetRAUC': test_blend
})

out = 'submission_final_optimized.csv'
submission.to_csv(out, index=False)
print(f"\nSaved → {out}")
print(f"Rows: {len(submission)} | Positives: {submission['TargetF1'].sum()} ({submission['TargetF1'].mean():.3f})")
print(submission.head(10).to_string(index=False))
