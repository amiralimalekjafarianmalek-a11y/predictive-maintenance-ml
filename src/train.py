import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay)
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data import ROOT, FEATURES, download, load, demo_data

def pipeline(model):
    prep=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),FEATURES[1:]),('type',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),['Type'])])
    return Pipeline([('preprocess',prep),('model',model)])

def run(X,y,out,source):
    out.mkdir(parents=True,exist_ok=True)
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtrain,Xval,ytrain,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    candidates={'dummy':(DummyClassifier(strategy='prior'),{}),'logistic':(LogisticRegression(class_weight='balanced',max_iter=1000),{'model__C':[.1,1,10]}),'random_forest':(RandomForestClassifier(n_estimators=120,class_weight='balanced',random_state=42,n_jobs=1),{'model__max_depth':[6,12,None]}),'gradient_boosting':(HistGradientBoostingClassifier(random_state=42,class_weight='balanced'),{'model__max_leaf_nodes':[15,31]})}
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    searches={}
    for name,(model,grid) in candidates.items():
        search=GridSearchCV(pipeline(model),grid,scoring='average_precision',cv=cv,n_jobs=1)
        search.fit(Xtrain,ytrain); searches[name]=search
    scores={name:float(s.best_score_) for name,s in searches.items()}
    winner=max(scores,key=scores.get); model=searches[winner].best_estimator_
    pv=model.predict_proba(Xval)[:,1]; p,r,t=precision_recall_curve(yval,pv)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12); threshold=float(t[np.argmax(f)])
    prob=model.predict_proba(Xtest)[:,1]; pred=(prob>=threshold).astype(int)
    metrics={'source':source,'rows':len(X),'split_sizes':{'train':len(Xtrain),'validation':len(Xval),'test':len(Xtest)},'positive_rate':float(y.mean()),'winner':winner,'cv_average_precision':scores,'best_params':searches[winner].best_params_,'threshold':threshold,'test':{'average_precision':average_precision_score(ytest,prob),'roc_auc':roc_auc_score(ytest,prob),'precision':precision_score(ytest,pred,zero_division=0),'recall':recall_score(ytest,pred,zero_division=0),'f1':f1_score(ytest,pred,zero_division=0),'confusion_matrix':confusion_matrix(ytest,pred,labels=[0,1]).tolist()}}
    joblib.dump({'pipeline':model,'threshold':threshold,'source':source},out/'model.joblib')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    for name,display in [('confusion_matrix',ConfusionMatrixDisplay.from_predictions(ytest,pred,labels=[0,1])),('precision_recall',PrecisionRecallDisplay.from_predictions(ytest,prob))]:
        display.figure_.tight_layout(); display.figure_.savefig(out/f'{name}.png',dpi=150); plt.close(display.figure_)
    importance=permutation_importance(model,Xtest,ytest,scoring='average_precision',n_repeats=5,random_state=42)
    pd.Series(importance.importances_mean,index=FEATURES).sort_values().plot.barh(figsize=(8,4)); plt.xlabel('Decrease in average precision'); plt.tight_layout(); plt.savefig(out/'importance.png',dpi=150); plt.close()
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--csv',type=Path); parser.add_argument('--demo',action='store_true'); parser.add_argument('--out',type=Path); args=parser.parse_args()
    if args.demo and args.csv: parser.error('Choose --demo or --csv')
    X,y=demo_data() if args.demo else load(args.csv or download())
    run(X,y,args.out or ROOT/('demo_artifacts' if args.demo else 'artifacts'),'synthetic demo' if args.demo else 'AI4I / supplied CSV')
