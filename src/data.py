from pathlib import Path
import pandas as pd
import numpy as np
import urllib.request
import zipfile
import io

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip'
FEATURES = ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
TARGET = 'Machine failure'

def download(path=ROOT/'data/ai4i2020.csv'):
    path = Path(path)
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                name = next(n for n in archive.namelist() if n.endswith('ai4i2020.csv'))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
    return path

def load(path):
    df = pd.read_csv(path)
    if not set(FEATURES + [TARGET]).issubset(df.columns):
        raise ValueError('Missing required AI4I columns')
    if not df[TARGET].isin([0,1]).all():
        raise ValueError('Target must be binary and nonmissing')
    return df[FEATURES].copy(), df[TARGET].astype(int)

def demo_data(n=3000):
    """Independent synthetic fixture; never a substitute for AI4I evaluation."""
    r = np.random.default_rng(42)
    air = r.normal(300,2,n); process=air+r.normal(10,1,n)
    speed=r.normal(1500,150,n); torque=r.normal(40,9,n); wear=r.uniform(0,250,n)
    risk=-5 + .025*(wear-100)+.11*(torque-40)+.004*(1500-speed)
    y=r.binomial(1,1/(1+np.exp(-risk)))
    return pd.DataFrame(dict(zip(FEATURES,[r.choice(['L','M','H'],n),air,process,speed,torque,wear]))),pd.Series(y,name=TARGET)
