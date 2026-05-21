import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 42
N_SPLITS = 5
np.random.seed(RANDOM_STATE)

train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')
climate = pd.read_csv('climate_features.csv')

if 'deathdate' in climate.columns:
    climate = climate.drop(columns=['deathdate'])

train_df = train_df.merge(climate, on='ID', how='left')
test_df = test_df.merge(climate, on='ID', how='left')

def engineer_features(df):
    df = df.copy()

    df['deathdate'] = pd.to_datetime(df['deathdate'])
    df['month'] = df['deathdate'].dt.month
    df['quarter'] = df['deathdate'].dt.quarter
    df['day_of_year'] = df['deathdate'].dt.dayofyear
    df['week_of_year'] = df['deathdate'].dt.isocalendar().week.astype(int)
    df['day_of_week'] = df['deathdate'].dt.dayofweek

    df['is_long_rains'] = df['month'].isin([3, 4, 5]).astype(int)
    df['is_short_rains'] = df['month'].isin([10, 11]).astype(int)
    df['is_dry_season'] = df['month'].isin([6, 7, 8, 9]).astype(int)

    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    df['age_squared'] = df['age'] ** 2
    df['age_cubed'] = df['age'] ** 3
    df['age_log'] = np.log1p(df['age'])
    df['age_sqrt'] = np.sqrt(df['age'])
    df['age_reciprocal'] = 1 / (df['age'] + 1)
    df['age_bin'] = pd.cut(df['age'], bins=[0, 1, 5, 15, 35, 60, 80, 200], labels=[0, 1, 2, 3, 4, 5, 6]).astype(float)
    df['is_infant'] = (df['age'] < 1).astype(int)
    df['is_child'] = (df['age'] < 5).astype(int)
    df['is_elderly'] = (df['age'] >= 65).astype(int)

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

    df['precip_log'] = np.log1p(df['precipitation'])
    df['precip_sqrt'] = np.sqrt(df['precipitation'])
    df['precip_squared'] = df['precipitation'] ** 2
    df['precip_cubed'] = df['precipitation'] ** 3
    df['heavy_rain'] = (df['precipitation'] > 10).astype(int)
    df['moderate_rain'] = ((df['precipitation'] > 2) & (df['precipitation'] <= 10)).astype(int)
    df['drought'] = (df['precipitation'] < 0.5).astype(int)

    if 'rain_sum_30d' in df.columns:
        df['rain_30d_log'] = np.log1p(df['rain_sum_30d'])
        df['rain_30d_sqrt'] = np.sqrt(np.maximum(0, df['rain_sum_30d']))
        df['rain_30d_heavy'] = (df['rain_sum_30d'] > 150).astype(int)
        df['rain_30d_drought'] = (df['rain_sum_30d'] < 10).astype(int)
        df['rain_daily_avg'] = df['rain_sum_30d'] / 30
        df['rain_vs_30d'] = df['precipitation'] - df['rain_daily_avg']
        df['rain_anomaly'] = df['precipitation'] / (df['rain_daily_avg'] + 0.1)

    if 'tavg_30d' in df.columns:
        df['tavg_30d_sq'] = df['tavg_30d'] ** 2
        df['temp_vs_30d'] = df['avg_temperature'] - df['tavg_30d']
        df['temp_anomaly'] = df['temp_vs_30d'] / (np.abs(df['tavg_30d']) + 1)
        df['heat_stress_30d'] = np.maximum(0, df['tavg_30d'] - 28)
        df['cold_stress_30d'] = np.maximum(0, 10 - df['tavg_30d'])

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

    if 'elevation' in df.columns:
        df['elevation_log'] = np.log1p(df['elevation'])
        df['elevation_sqrt'] = np.sqrt(np.maximum(0, df['elevation']))
        df['elevation_sq'] = df['elevation'] ** 2
        df['elevation_temp'] = df['elevation'] * df['avg_temperature'] / 1000
        df['elevation_precip'] = df['elevation'] * df['precipitation'] / 1000
        df['lapse_rate_temp'] = df['avg_temperature'] - (df['elevation'] * 0.0065)
        df['high_altitude'] = (df['elevation'] > 1500).astype(int)

    if 'slope' in df.columns:
        df['slope_log'] = np.log1p(df['slope'])
        df['steep'] = (df['slope'] > 15).astype(int)
        df['slope_precip'] = df['slope'] * df['precip_log']
        if 'rain_sum_30d' in df.columns:
            df['slope_rain_30d'] = df['slope'] * df['rain_30d_log']

    if 'latitude' in df.columns and 'longitude' in df.columns:
        df['dist_equator'] = np.abs(df['latitude'])
        df['lat_lon_prod'] = df['latitude'] * df['longitude']
        df['lat_sin'] = np.sin(np.radians(df['latitude']))
        df['lat_cos'] = np.cos(np.radians(df['latitude']))
        df['lon_sin'] = np.sin(np.radians(df['longitude']))
        df['lon_cos'] = np.cos(np.radians(df['longitude']))

    df['heat_index'] = df['avg_temperature'] + df['precip_log'] * 0.5
    df['drought_index'] = np.maximum(0, 30 - df['avg_temperature']) / (df['precipitation'] + 1)
    df['climate_stress'] = (df['heat_stress'] * 0.4 + df['cold_stress'] * 0.3 + df['precip_log'] * 0.3)
    df['temp_precip_ratio'] = df['avg_temperature'] / (df['precipitation'] + 1)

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

    if 'tavg_30d' in df.columns:
        df['age_temp_30d'] = df['age_log'] * df['tavg_30d']

    if 'ndvi_30d' in df.columns:
        df['child_ndvi'] = df['is_child'] * df['ndvi_30d']
        df['elderly_ndvi'] = df['is_elderly'] * df['ndvi_30d']

    return df

train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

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

imp = SimpleImputer(strategy='median')
X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)
X_test_imp = pd.DataFrame(imp.transform(X_test), columns=X.columns)

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

oof_rf = np.zeros(len(X_imp))
oof_gb = np.zeros(len(X_imp))
oof_et = np.zeros(len(X_imp))
oof_lr = np.zeros(len(X_imp))
oof_mlp = np.zeros(len(X_imp))

test_rf = np.zeros(len(X_test_imp))
test_gb = np.zeros(len(X_test_imp))
test_et = np.zeros(len(X_test_imp))
test_lr = np.zeros(len(X_test_imp))
test_mlp = np.zeros(len(X_test_imp))

for fold, (tr, val) in enumerate(cv.split(X_imp, y)):
    X_tr, X_val = X_imp.iloc[tr], X_imp.iloc[val]
    y_tr, y_val = y.iloc[tr], y.iloc[val]

    rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_split=5, 
                               min_samples_leaf=2, max_features='sqrt', random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    oof_rf[val] = rf.predict_proba(X_val)[:, 1]
    test_rf += rf.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, 
                                   min_samples_split=5, min_samples_leaf=2, subsample=0.8, 
                                   max_features='sqrt', random_state=RANDOM_STATE)
    gb.fit(X_tr, y_tr)
    oof_gb[val] = gb.predict_proba(X_val)[:, 1]
    test_gb += gb.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    et = ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_split=5, 
                              min_samples_leaf=2, max_features='sqrt', random_state=RANDOM_STATE, n_jobs=-1)
    et.fit(X_tr, y_tr)
    oof_et[val] = et.predict_proba(X_val)[:, 1]
    test_et += et.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_tr, y_tr)
    oof_lr[val] = lr.predict_proba(X_val)[:, 1]
    test_lr += lr.predict_proba(X_test_imp)[:, 1] / N_SPLITS

    mlp = MLPClassifier(hidden_layer_sizes=(50,), activation='relu', solver='adam', 
                        alpha=0.001, max_iter=500, random_state=RANDOM_STATE)
    mlp.fit(X_tr, y_tr)
    oof_mlp[val] = mlp.predict_proba(X_val)[:, 1]
    test_mlp += mlp.predict_proba(X_test_imp)[:, 1] / N_SPLITS

def weighted_score(f1, auc):
    return 0.6 * f1 + 0.4 * auc

best_ws, best_w = 0, (0.2, 0.3, 0.2, 0.2, 0.1)

for w1 in np.arange(0.0, 1.01, 0.1):
    for w2 in np.arange(0.0, 1.01, 0.1):
        for w3 in np.arange(0.0, 1.01, 0.1):
            for w4 in np.arange(0.0, 1.01, 0.1):
                w5 = 1.0 - w1 - w2 - w3 - w4
                if not (0 <= w5 <= 1):
                    continue
                blend = w1 * oof_rf + w2 * oof_gb + w3 * oof_et + w4 * oof_lr + w5 * oof_mlp
                sc = weighted_score(
                    f1_score(y, (blend >= 0.5).astype(int)),
                    roc_auc_score(y, blend)
                )
                if sc > best_ws:
                    best_ws, best_w = sc, (w1, w2, w3, w4, w5)

w1, w2, w3, w4, w5 = best_w
oof_blend = w1 * oof_rf + w2 * oof_gb + w3 * oof_et + w4 * oof_lr + w5 * oof_mlp
test_blend = w1 * test_rf + w2 * test_gb + w3 * test_et + w4 * test_lr + w5 * test_mlp

submission = pd.DataFrame({
    'ID': test_df['ID'],
    'TargetF1': (test_blend >= 0.5).astype(int),
    'TargetRAUC': test_blend
})

submission.to_csv('Advanced_Model.csv', index=False)
