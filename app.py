import json
from io import BytesIO
import joblib
import pandas as pd
import streamlit as st
from src.data import ROOT, FEATURES

st.set_page_config(page_title='Industrial Predictive Maintenance', page_icon='⚙️', layout='wide')
st.title('Industrial Predictive Maintenance')
st.caption('Machine failure classification | AI4I 2020 | scikit-learn')
st.warning('Educational prototype using synthetic observations. Not validated for industrial safety decisions. Scores are not calibrated probabilities.')
folder = ROOT / 'artifacts'
path = folder / 'model.joblib'
if not path.exists():
    st.info('Train the model first: python -m src.train --csv data/ai4i2020.csv')
    st.stop()

@st.cache_resource
def get_model(path, modified):
    return joblib.load(path)

bundle = get_model(path, path.stat().st_mtime_ns)
model, threshold = bundle['pipeline'], bundle['threshold']
metrics = json.loads((folder/'metrics.json').read_text()) if (folder/'metrics.json').exists() else None
single, batch, evaluation = st.tabs(['Single prediction', 'Batch prediction', 'Model evaluation'])
with single:
    st.subheader('Operating conditions')
    with st.form('prediction'):
        a,b = st.columns(2)
        with a:
            typ = st.selectbox('Product type', ['L','M','H'])
            air = st.number_input('Air temperature (K)',280.,330.,300.,step=.1)
            process = st.number_input('Process temperature (K)',280.,350.,310.,step=.1)
        with b:
            speed = st.number_input('Rotational speed (rpm)',500.,3500.,1500.,step=1.)
            torque = st.number_input('Torque (Nm)',0.,100.,40.,step=.1)
            wear = st.number_input('Tool wear (min)',0.,300.,120.,step=1.)
        submit = st.form_submit_button('Predict', type='primary')
    if submit:
        row = pd.DataFrame([[typ,air,process,speed,torque,wear]],columns=FEATURES)
        score = float(model.predict_proba(row)[0,1])
        a,b = st.columns(2)
        a.metric('Model failure score',f'{score:.1%}')
        b.metric('Alert threshold',f'{threshold:.1%}')
        st.progress(score)
        if score >= threshold:
            st.error('ALERT — Elevated model score. Review operating conditions.')
        else:
            st.success('Below alert threshold — does not guarantee safe operation.')
with batch:
    st.subheader('Batch inference')
    st.caption('Upload CSV with the six exact AI4I feature names. Extra columns are ignored.')
    sample = pd.DataFrame([['L',300,310,1500,40,120],['L',298.9,309.1,2861,4.6,143]],columns=FEATURES)
    st.download_button('Download example CSV',sample.to_csv(index=False),'example.csv','text/csv')
    file = st.file_uploader('Upload CSV',type=['csv'])
    if file is not None:
        try:
            frame = pd.read_csv(BytesIO(file.getvalue()))
            if frame.empty or len(frame)>100000:
                raise ValueError('Provide between 1 and 100,000 rows.')
            missing = set(FEATURES)-set(frame.columns)
            if missing:
                raise ValueError('Missing columns: '+', '.join(sorted(missing)))
            X = frame[FEATURES].copy()
            if not X['Type'].isin(['L','M','H']).all():
                raise ValueError('Type must be L, M or H.')
            limits = [(280,330),(280,350),(500,3500),(0,100),(0,300)]
            for col,(lo,hi) in zip(FEATURES[1:],limits):
                X[col] = pd.to_numeric(X[col],errors='raise')
                if not X[col].between(lo,hi).all():
                    raise ValueError(f'{col}: all values must be between {lo} and {hi}.')
            scores = model.predict_proba(X)[:,1]
            result = frame.copy()
            result['failure_score'] = scores
            result['model_alert'] = (scores>=threshold).astype(int)
            a,b = st.columns(2)
            a.metric('Rows scored',len(result)); b.metric('Alerts',int(result['model_alert'].sum()))
            st.dataframe(result.head(1000),use_container_width=True)
            st.download_button('Download predictions',result.to_csv(index=False),'predictions.csv','text/csv')
        except (ValueError,TypeError,pd.errors.ParserError) as e:
            st.error(str(e))
with evaluation:
    st.subheader('Held-out model evaluation')
    if metrics:
        t=metrics['test']; cm=t['confusion_matrix']; total=sum(map(sum,cm))
        st.caption(f"Source: {metrics['source']} | Selected model: {metrics['winner']} | Test rows: {total:,}")
        cols=st.columns(3)
        for i,(label,value) in enumerate([('Accuracy',(cm[0][0]+cm[1][1])/total),('ROC-AUC',t['roc_auc']),('Average precision',t['average_precision']),('Precision',t['precision']),('Recall',t['recall']),('F1',t['f1'])]):
            cols[i%3].metric(label,f'{value:.2%}')
        st.subheader('Cross-validation average precision')
        st.bar_chart(pd.Series(metrics['cv_average_precision'],name='Average precision'))
        for name,label in [('confusion_matrix','Confusion matrix'),('precision_recall','Precision–recall curve'),('importance','Permutation feature importance')]:
            if (folder/f'{name}.png').exists():
                st.subheader(label); st.image(str(folder/f'{name}.png'))
        with st.expander('Raw metrics'):
            st.json(metrics)
    else:
        st.info('No evaluation metrics found.')
