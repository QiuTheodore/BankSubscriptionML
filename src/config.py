from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/bank-full.csv'
PROCESSED = ROOT / 'data/processed'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
SEED = 42
TARGET = 'y'
NUMERIC = ['age', 'balance', 'pdays', 'previous']
CATEGORICAL = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'poutcome']
FEATURES = NUMERIC + CATEGORICAL
EXCLUDED = ['duration', 'campaign', 'contact', 'day', 'month']
CATEGORIES = {
 'job': ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'],
 'marital': ['divorced', 'married', 'single', 'unknown'],
 'education': ['primary', 'secondary', 'tertiary', 'unknown'],
 'default': ['no', 'yes', 'unknown'], 'housing': ['no', 'yes', 'unknown'], 'loan': ['no', 'yes', 'unknown'],
 'poutcome': ['failure', 'other', 'success', 'unknown']}
