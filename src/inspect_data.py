from .config import RAW
from .preprocess_data import read_csv

def inspect(path=RAW):
    df = read_csv(path)
    print('Shape:', df.shape)
    print(df.dtypes)
    print('Missing values:\n', df.isna().sum())
    print('Exact duplicates:', df.duplicated().sum())
    print('Label counts:\n', df['y'].value_counts(dropna=False))
    print(df.describe(include='all').to_string())

if __name__ == '__main__':
    inspect()
