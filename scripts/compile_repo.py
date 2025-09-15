# 
def OHE():
    try:
        # scikit-learn >= 1.4 (sparse removed, use sparse_output)
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        # scikit-learn <= 1.3
        return OneHotEncoder(handle_unknown='ignore', sparse=False)
import os, re, math, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

REPO_DIR = os.path.dirname(os.path.dirname(__file__)) if __file__ else '.'
DATA_DIR = os.path.join(REPO_DIR, 'data')
ART_DIR  = os.path.join(REPO_DIR, 'artifacts')
PLOT_DIR = os.path.join(REPO_DIR, 'plots')
for d in [ART_DIR, PLOT_DIR]: os.makedirs(d, exist_ok=True)

RAW = os.path.join(DATA_DIR, 'ncr_ride_bookings.csv')
assert os.path.exists(RAW), 'Place raw CSV at data/ncr_ride_bookings.csv'

def find_col(df, patterns):
    for pat in patterns:
        for c in df.columns:
            if re.search(pat, c, re.I): return c
    return None

def try_parse_datetime(s): 
    return pd.to_datetime(s, errors='coerce', infer_datetime_format=True)
def topk_otherize(s, k=30):
    s = s.astype(str); top = s.value_counts().head(k).index
    return s.where(s.isin(top), 'Other')
def robust_thresholds(x):
    x = pd.to_numeric(x, errors='coerce').dropna()
    if x.empty: return None
    p01, p99 = np.percentile(x, [1,99]); q1,q3 = np.percentile(x,[25,75]); iqr=q3-q1
    return {'p01':float(p01),'p99':float(p99),'q1':float(q1),'q3':float(q3),'low_iqr':float(q1-1.5*iqr),'high_iqr':float(q3+1.5*iqr)}
def winsorize(x,p01,p99): 
    return pd.to_numeric(x, errors='coerce').clip(p01,p99)

raw = pd.read_csv(RAW); df = raw.drop_duplicates().copy()

# Datetime
date_like = [c for c in df.columns if re.search(r'(date|time|timestamp|datetime|pickup|drop)', c, re.I)]
cand = [(c, try_parse_datetime(df[c])) for c in date_like if try_parse_datetime(df[c]).notna().mean() > 0.6]
if cand:
    df['booking_datetime'] = sorted(cand, key=lambda t: (['booking datetime','booking time','request time','created at','date time','datetime','date'].index(t[0].lower()) if t[0].lower() in ['booking datetime','booking time','request time','created at','date time','datetime','date'] else 999))[0][1]
else:
    df['booking_datetime'] = pd.NaT
ts = pd.to_datetime(df['booking_datetime'], errors='coerce')
df['booking_hour'] = ts.dt.hour; df['booking_dow'] = ts.dt.dayofweek; df['booking_month'] = ts.dt.month

# Numeric coercion
num_pat = re.compile(r'(value|fare|amount|revenue|price|total|distance|km|rating|vtat|ctat|wait|time|duration|latency|surge|tip)', re.I)
for c in [c for c in df.columns if num_pat.search(c) and c!='booking_datetime']:
    df[c] = pd.to_numeric(df[c], errors='coerce'); df.loc[df[c] < 0, c] = np.nan
for rcol in [c for c in df.columns if re.search('rating', c, re.I) and pd.api.types.is_numeric_dtype(df[c])]:
    df.loc[(df[rcol]<1)|(df[rcol]>5), rcol] = np.nan

# Strings
for c in [c for c in df.columns if df[c].dtype=='O']:
    s = df[c].astype(str).str.strip().str.replace(r'\s+',' ',regex=True)
    df[c] = np.where((s.str.len()<=5)&(s.str.upper()==s), s, s.str.title())

status = find_col(df,[r'(status)$', r'ride.*status', r'booking.*status'])
vehicle= find_col(df,[r'(vehicle|car.*type)'])
payment= find_col(df,[r'(payment|pay.*method)'])
value  = find_col(df,[r'(income|booking.*value|fare(\s|_)?amount|total.*(amount|fare|bill)|revenue)'])
dist   = find_col(df,[r'(distance|km)'])
vtat   = find_col(df,[r'vtat|vendor.*turn.*around|vehicle.*turn.*around'])
ctat   = find_col(df,[r'ctat|customer.*turn.*around'])
pickup = find_col(df,[r'(pickup|origin|from).*location'])
drop   = find_col(df,[r'(drop|destination|to).*location'])

if value and dist: df['value_per_km'] = df[value] / df[dist]
for col,k in [(vehicle,15),(payment,10),(pickup,30),(drop,30),(status,20)]:
    if col and df[col].dtype=='O': df[col] = topk_otherize(df[col], k)

# Outliers
num_targets = [c for c in [dist,value,vtat,ctat,'value_per_km'] if c and c in df.columns]
thr_rows=[]
for c in num_targets:
    t = robust_thresholds(df[c]); 
    if t: 
        thr_rows.append({'feature':c, **t})
        df[f'{c}__p01p99_wins'] = winsorize(df[c], t['p01'], t['p99'])
        df[f'{c}__is_high_iqr'] = (pd.to_numeric(df[c], errors='coerce') > t['high_iqr']).astype('Int64')
        df[f'{c}__is_low_iqr']  = (pd.to_numeric(df[c], errors='coerce') < t['low_iqr']).astype('Int64')
pd.DataFrame(thr_rows).to_csv(os.path.join(ART_DIR,'outlier_thresholds.csv'), index=False)
df.to_csv(os.path.join(DATA_DIR,'ncr_ride_bookings_clean.csv'), index=False)
df.to_csv(os.path.join(DATA_DIR,'processed_for_modeling.csv'), index=False)

# EDA plots
def save_hist(series, title, xlabel, fname):
    x = pd.to_numeric(series, errors='coerce').dropna()
    if x.empty: return
    import matplotlib.pyplot as plt
    fig = plt.figure(); plt.hist(x, bins=40); plt.title(title); plt.xlabel(xlabel); plt.ylabel('Count'); plt.tight_layout(); fig.savefig(os.path.join(PLOT_DIR,fname)); plt.close(fig)
if dist: save_hist(df[dist], 'Ride Distance Distribution', 'Distance', 'hist_distance.png')
if value: save_hist(df[value], 'Booking Value Distribution', 'Value', 'hist_value.png')
if 'value_per_km' in df.columns: save_hist(df['value_per_km'], 'Value per km Distribution', 'Value per km', 'hist_value_per_km.png')
if vtat: save_hist(df[vtat], 'VTAT Distribution', 'VTAT', 'hist_vtat.png')
if ctat: save_hist(df[ctat], 'CTAT Distribution', 'CTAT', 'hist_ctat.png')
if value and dist:
    samp = df[[value, dist]].dropna().sample(min(6000, df[[value, dist]].dropna().shape[0]), random_state=42)
    fig=plt.figure(); plt.scatter(samp[dist], samp[value], s=8, alpha=0.4); plt.title('Booking Value vs Ride Distance (sample)'); plt.xlabel('Ride Distance'); plt.ylabel('Booking Value'); plt.tight_layout(); fig.savefig(os.path.join(PLOT_DIR,'scatter_value_vs_distance.png')); plt.close(fig)

# Clustering (profiles)
cluster_feats = [c for c in [f'{dist}__p01p99_wins','value_per_km__p01p99_wins', f'{vtat}__p01p99_wins', f'{ctat}__p01p99_wins', 'booking_hour','booking_dow'] if c in df.columns]
if cluster_feats:
    base = df[df[value].notna()].copy()
    data = base[cluster_feats].dropna()
    if len(data)>=400:
        scaler=StandardScaler(); X=scaler.fit_transform(data.values)
        km = MiniBatchKMeans(n_clusters=4, random_state=11, batch_size=512, n_init=10).fit(X)
        base = base.loc[data.index].copy(); base['cluster']=km.labels_; base.to_csv(os.path.join(ART_DIR,'valued_rides_with_clusters.csv'), index=False)
        prof=[]
        for cid,g in base.groupby('cluster'):
            row={'cluster':int(cid), 'n':int(len(g))}
            for c in [value,dist,'value_per_km',vtat,ctat,'booking_hour','booking_dow']:
                if c in g.columns: row[f'{c}__median']=float(pd.to_numeric(g[c], errors='coerce').median())
            prof.append(row)
        pd.DataFrame(prof).sort_values('n', ascending=False).to_csv(os.path.join(ART_DIR,'cluster_profiles.csv'), index=False)

# Modeling (Ridge vs GBM + Baseline) with temporal holdout
dfm = df[df[value].notna()].copy()
ts = pd.to_datetime(dfm['booking_datetime'], errors='coerce'); dfm['is_holdout_time'] = ts >= ts.quantile(0.90)
num = [c for c in dfm.columns if pd.api.types.is_numeric_dtype(dfm[c]) and c!=value]
num = [c for c in num if not re.search(r'(amount|bill|fare|booking.*value|income|revenue)$', c, re.I)]
num = [c for c in num if re.search(r'(distance|km|rating|vtat|ctat|wait|duration|latency|hour|dow|month|wins|sin|cos|value_per_km)', c, re.I)]
cat = [c for c in dfm.select_dtypes(include='object').columns if c!=value]
parents = [p for p in cat if re.search(r'(payment|vehicle|pickup|drop|status|date)', p, re.I)][:3]

train = dfm.loc[~dfm['is_holdout_time']].sample(min(8000, (~dfm['is_holdout_time']).sum()), random_state=10)
test  = dfm.loc[dfm['is_holdout_time']]
Xtr, ytr = train[num+parents], train[value].astype(float)
Xte, yte = test[num+parents],  test[value].astype(float)


prep = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OHE())]), parents)
])

ridge = Pipeline([('prep', prep), ('model', RidgeCV(alphas=[0.1,1.0,10.0], cv=3))]).fit(Xtr,ytr)
gbm   = Pipeline([('prep', prep), ('model', GradientBoostingRegressor(n_estimators=300, learning_rate=0.06, max_depth=3, random_state=42))]).fit(Xtr,ytr)
base  = Pipeline([('prep', prep), ('model', DummyRegressor(strategy='mean'))]).fit(Xtr,ytr)

def metrics(y, p): 
    return {'MAE': float(mean_absolute_error(y, p)), 'RMSE': float((mean_squared_error(y, p)) ** 0.5), 'R2': float(r2_score(y, p))}
res = pd.DataFrame([
    {'model':'BaselineMean', **metrics(yte, base.predict(Xte))},
    {'model':'RidgeCV',      **metrics(yte, ridge.predict(Xte))},
    {'model':'GradientBoosting', **metrics(yte, gbm.predict(Xte))},
]).sort_values(['RMSE','MAE'])
res.to_csv(os.path.join(ART_DIR,'holdout_metrics.csv'), index=False)

# Plots
fig=plt.figure(); plt.bar(res['model'], res['MAE']); plt.title('Holdout MAE'); plt.xlabel('Model'); plt.ylabel('MAE'); plt.xticks(rotation=45, ha='right'); plt.tight_layout(); fig.savefig(os.path.join(PLOT_DIR,'metrics_mae.png')); plt.close(fig)
fig=plt.figure(); plt.bar(res['model'], res['RMSE']); plt.title('Holdout RMSE'); plt.xlabel('Model'); plt.ylabel('RMSE'); plt.xticks(rotation=45, ha='right'); plt.tight_layout(); fig.savefig(os.path.join(PLOT_DIR,'metrics_rmse.png')); plt.close(fig)

print('Artifacts and plots generated. See artifacts/ and plots/.')
