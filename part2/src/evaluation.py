from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,pacf
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
warnings.filterwarnings('ignore')
from config import R,X
from preprocessing import prepare
from diagnostics import diagnose
from training import candidate_orders,fit_model
H=[]; M=[]; P=[]; DI=[]; ERR=[]
def evaluate(t,v,scheme,k):
 y,z=prepare(t)
 weekly=diagnose(y,scheme,k,DI)
 configs=candidate_orders(weekly)
 for model in ["SARIMA","SARIMAX"]:
  h,f,ex,search=fit_model(y,z,model,configs,scheme,k,H,ERR)
  start=time.perf_counter(); pred=f.get_prediction().predicted_mean
  if v.date.max()>y.index[-1]:
   ix=pd.date_range(y.index[-1]+pd.Timedelta(days=1),v.date.max()); future=pd.DataFrame([z[z.index.month==d.month].mean().fillna(0).values for d in ix],index=ix,columns=z.columns); pred=pd.concat([pred,f.get_forecast(len(ix),exog=future if ex is not None else None).predicted_mean])
  b=pred.reindex(v.date).to_numpy(); mask=np.isfinite(b); actual=v.target.to_numpy()[mask]; b=b[mask]; M.append(dict(**h,rmse=mean_squared_error(actual,b)**.5,mae=mean_absolute_error(actual,b),r2=r2_score(actual,b),n=len(v),n_scored=len(b),search_seconds=search,inference_seconds=time.perf_counter()-start)); p=v.loc[mask,['row_id','date','id','target']].copy();p['prediction']=b;p['model']=model;p['scheme']=scheme;p['fold']=k;P.append(p)
  if scheme=='test':
   f.save(R/(model+'.pkl')); plt.figure();plt.plot(f.resid);plt.title(model+' training residuals');plt.savefig(R/'figures'/f'{model}_residuals.png');plt.close()
  print(scheme,k,model,M[-1]['rmse'],flush=True)
 pd.DataFrame(H).to_csv(R/'hyperparameters.csv',index=False);pd.DataFrame(M).to_csv(R/'results.csv',index=False);pd.DataFrame(DI).to_csv(R/'Exploratory_temporal.csv',index=False);pd.DataFrame(ERR).to_csv(R/'errors.csv',index=False)
