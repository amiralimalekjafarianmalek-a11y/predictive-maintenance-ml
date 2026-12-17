from src.data import download, load, ROOT
import matplotlib.pyplot as plt
import pandas as pd

def main():
    X,y=load(download()); out=ROOT/'artifacts'; out.mkdir(exist_ok=True)
    print(X.describe(include='all')); print(X.isna().sum()); print(y.value_counts())
    y.value_counts().sort_index().plot.bar(); plt.title('Class distribution'); plt.tight_layout(); plt.savefig(out/'class_distribution.png'); plt.close()
    X.select_dtypes('number').hist(figsize=(10,7)); plt.tight_layout(); plt.savefig(out/'feature_distributions.png'); plt.close()
    pd.concat([X.select_dtypes('number'),y],axis=1).corr().to_csv(out/'correlation.csv')
if __name__=='__main__': main()
