import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import FEATURES, NUMERIC, CATEGORICAL, TARGET, SEED, EXCLUDED, PROCESSED, RESULTS

def read_csv(path):
    return pd.read_csv(path, sep=None, engine='python')

def clean_frame(df, require_label=True):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    needed = FEATURES + ([TARGET] if require_label else [])
    missing = set(needed) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    out = df[needed].copy()
    for c in NUMERIC:
        original = out[c]
        out[c] = pd.to_numeric(original, errors='coerce').astype(float)
        invalid = original.notna() & out[c].isna()
        if invalid.any():
            raise ValueError(f'{c}: {int(invalid.sum())} nonnumeric values')
        if np.isinf(out[c]).any():
            raise ValueError(f'{c}: infinite values')
    for c, minimum, maximum in [('age', 18, 120), ('pdays', -1, np.inf), ('previous', 0, np.inf)]:
        v = out[c].dropna()
        if ((v < minimum) | (v > maximum) | (v % 1 != 0)).any():
            raise ValueError(f'{c}: out-of-range or noninteger value')
    for c in CATEGORICAL:
        out[c] = out[c].astype('string').str.strip().str.lower().replace('', pd.NA).fillna('unknown').astype(object)
    if require_label:
        labels = out[TARGET].astype('string').str.strip().str.lower().map({'yes':1,'no':0,'1':1,'0':0,'1.0':1,'0.0':0})
        if labels.isna().any():
            raise ValueError('Labels must be verified yes/no or 1/0; missing labels are not imputed.')
        out[TARGET] = labels.astype(int)
    return out

def preprocess(scale=False):
    numeric_steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True))]
    if scale:
        numeric_steps.append(('scale', StandardScaler()))
    return ColumnTransformer([
        ('numeric', Pipeline(numeric_steps), NUMERIC),
        ('categorical', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL)
    ])

def prepare(path):
    raw = read_csv(path)
    report = {'raw_rows': len(raw), 'raw_columns': list(raw.columns),
              'raw_missing': raw.isna().sum().astype(int).to_dict(),
              'raw_exact_duplicate_rows': int(raw.duplicated().sum()),
              'excluded_features': EXCLUDED, 'features': FEATURES}
    # Remove exact duplicate source records only, not different customers sharing attributes.
    cleaned = clean_frame(raw.drop_duplicates())
    if cleaned[TARGET].nunique() != 2:
        raise ValueError('Training data must contain both classes.')
    train, val = train_test_split(cleaned, test_size=.2, random_state=SEED, stratify=cleaned[TARGET])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED/'train.csv', index=False)
    val.to_csv(PROCESSED/'validation.csv', index=False)
    report.update({'clean_rows':len(cleaned), 'train_rows':len(train), 'validation_rows':len(val),
                   'positive_rate':float(cleaned[TARGET].mean()), 'train_positive_rate':float(train[TARGET].mean()),
                   'validation_positive_rate':float(val[TARGET].mean()),
                   'clean_missing':cleaned.isna().sum().astype(int).to_dict(),
                   'unknown_counts':{c:int((cleaned[c]=='unknown').sum()) for c in CATEGORICAL}})
    (RESULTS/'data_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return train.reset_index(drop=True), val.reset_index(drop=True)
