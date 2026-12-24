from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,pacf
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
warnings.filterwarnings('ignore')
from config import R
from evaluation import M,P
def consolidate():
 m=pd.DataFrame(M);m.to_csv(R/'experiments.csv',index=False);p=pd.concat(P);p.to_csv(R/'predictions.csv',index=False);rng=np.random.default_rng(42); rows=[]
 for (s,model),g in m[m.scheme!='learning'].groupby(['scheme','model']):
  for metric in ['rmse','mae','r2']:
   a=g[metric].values;boot=rng.choice(a,(5000,len(a)),replace=True).mean(1);rows.append(dict(scheme=s,model=model,metric=metric,mean=a.mean(),std=a.std(ddof=1) if len(a)>1 else np.nan,ci_low=np.quantile(boot,.025) if len(a)>1 else np.nan,ci_high=np.quantile(boot,.975) if len(a)>1 else np.nan))
 pd.DataFrame(rows).to_csv(R/'summary.csv',index=False);q=m[m.scheme.isin(['temporal','spatial','standard'])].groupby(['model','scheme']).rmse.mean().unstack();q['random_minus_temporal']=q.standard-q.temporal;q['random_minus_spatial']=q.standard-q.spatial;q.to_csv(R/'comparisons.csv');q[['temporal','spatial','standard']].plot.bar();plt.ylabel('RMSE');plt.tight_layout();plt.savefig(R/'figures/comparison.png');plt.close();m[m.scheme=='learning'].pivot(index='fold',columns='model',values='rmse').plot(marker='o');plt.savefig(R/'figures/learning_curve.png');plt.close()
 q=p[p.scheme=='test'].copy();q['month']=q.date.dt.to_period('M');q['sq']=(q.target-q.prediction)**2;q.groupby(['model','month']).sq.mean().pow(.5).to_csv(R/'monthly_rmse.csv');q.groupby(['model','id']).sq.mean().pow(.5).to_csv(R/'station_rmse.csv')
 for model,g in q.groupby('model'):
  g.groupby('date')[['target','prediction']].mean().plot();plt.tight_layout();plt.savefig(R/'figures'/f'{model}_test.png');plt.close()
