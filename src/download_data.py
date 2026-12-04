from io import BytesIO
from pathlib import Path
from urllib.request import urlopen, Request
from zipfile import ZipFile
import pandas as pd
from .config import RAW

URLS = ['https://archive.ics.uci.edu/static/public/222/bank+marketing.zip',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip']

def extract_bank(blob):
    with ZipFile(BytesIO(blob)) as z:
        for name in z.namelist():
            if Path(name).name == 'bank-full.csv':
                return z.read(name)
        for name in z.namelist():
            if Path(name).name == 'bank.zip':
                return extract_bank(z.read(name))
    raise ValueError('bank-full.csv not found in archive')

def download(path=RAW):
    path = Path(path)
    if path.exists():
        print(f'Using existing {path}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in URLS:
        try:
            with urlopen(Request(url, headers={'User-Agent':'BankSubscriptionML/1.0'}), timeout=45) as response:
                content = extract_bank(response.read())
            df = pd.read_csv(BytesIO(content), sep=';')
            if len(df) != 45211 or 'y' not in df:
                raise ValueError(f'Unexpected UCI dataset shape: {df.shape}')
            path.write_bytes(content)
            print(f'Downloaded {len(df):,} rows to {path}')
            return path
        except Exception as exc:
            errors.append(f'{url}: {exc}')
    raise RuntimeError('Download failed. Manually download bank-full.csv from https://archive.ics.uci.edu/dataset/222/bank+marketing and place it in data/raw/.\n' + '\n'.join(errors))

if __name__ == '__main__':
    download()
