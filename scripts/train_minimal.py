
def OHE():
    try:
        # scikit-learn >= 1.4 (sparse removed, use sparse_output)
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        # scikit-learn <= 1.3
        return OneHotEncoder(handle_unknown='ignore', sparse=False)
import re, numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def find_col(df, patterns):
    for pat in patterns:
        for c in df.columns:
            if re.search(pat, c, re.I): return c
    return None

df = pd.read_csv('data/processed_for_modeling.csv')
target = find_col(df, [r'(income|booking.*value|fare(\s|_)?amount|total.*(amount|fare|bill)|revenue)'])
ts = pd.to_datetime(df['booking_datetime'], errors='coerce')
df = df[df[target].notna()].copy()
df['is_holdout_time'] = ts >= ts.quantile(0.90)

num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c!=target]
num = [c for c in num if not re.search(r'(amount|bill|fare|booking.*value|income|revenue)$', c, re.I)]
num = [c for c in num if re.search(r'(distance|km|rating|vtat|ctat|wait|duration|latency|hour|dow|month|wins|sin|cos|value_per_km)', c, re.I)]
cat = [c for c in df.select_dtypes(include='object').columns if c!=target]
# pick top 3 parents (payment, vehicle, location)
parents = [p for p in cat if re.search(r'(payment|vehicle|pickup|drop|status|date)', p, re.I)][:3]

train = df.loc[~df['is_holdout_time']].sample(min(8000, (~df['is_holdout_time']).sum()), random_state=10)
test  = df.loc[df['is_holdout_time']]
Xtr, ytr = train[num+parents], train[target].astype(float)
Xte, yte = test[num+parents],  test[target].astype(float)

prep = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OHE())]), parents)
])
gbm = Pipeline([('prep', prep), ('model', GradientBoostingRegressor(n_estimators=300, learning_rate=0.06, max_depth=3, random_state=42))])
gbm.fit(Xtr, ytr)
pred = gbm.predict(Xte)
print({'MAE': mean_absolute_error(yte, pred), 'RMSE': (mean_squared_error(yte, pred)) ** 0.5, 'R2': r2_score(yte, pred)})
pd.DataFrame({'actual': yte.reset_index(drop=True), 'predicted': pd.Series(pred).reset_index(drop=True)}).to_csv('artifacts/holdout_predictions.csv', index=False)
