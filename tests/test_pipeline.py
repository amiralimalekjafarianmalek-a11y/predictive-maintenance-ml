import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.data import demo_data, FEATURES, TARGET, load
from src.train import pipeline

def test_leakage_and_prediction(tmp_path):
    X,y=demo_data(500); df=X.assign(**{TARGET:y,'TWF':y,'UDI':range(len(y))}); path=tmp_path/'data.csv'; df.to_csv(path,index=False)
    X,y=load(path); assert list(X.columns)==FEATURES
    model=pipeline(LogisticRegression()).fit(X,y)
    assert model.predict_proba(X.iloc[:5]).shape==(5,2)
    unknown=X.iloc[:1].copy(); unknown['Type']='unknown'; assert model.predict_proba(unknown).shape==(1,2)

def test_reproducibility():
    a,b=demo_data(100); c,d=demo_data(100); pd.testing.assert_frame_equal(a,c); pd.testing.assert_series_equal(b,d)
