from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,pacf
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
warnings.filterwarnings('ignore')
def candidate_orders(weekly):
 orders=[(0,0,0),(1,0,0),(0,0,1),(1,0,1),(0,1,0),(1,1,0),(2,0,0)]; configs=[(o,(0,0,0,0)) for o in orders]
 if weekly: configs += [((1,0,0),(1,0,0,7)),((1,0,0),(0,0,1,7))]
 return configs

def fit_model(y,z,model,configs,scheme,k,H,ERR):
 st=time.perf_counter(); fits=[]; ex=z if model=='SARIMAX' and z.shape[1] else None
 for o,s in configs:
  start=time.perf_counter()
  try:
   f=SARIMAX(y,exog=ex,order=o,seasonal_order=s,trend='c' if o[1]==0 else 'n').fit(disp=False,maxiter=25); h=dict(scheme=scheme,fold=k,model=model,order=str(o),seasonal_order=str(s),aic=f.aic,bic=f.bic,converged=f.mle_retvals['converged'],fit_seconds=time.perf_counter()-start);H.append(h)
   if np.isfinite(f.bic):fits.append((h,f))
  except Exception as e:ERR.append(dict(scheme=scheme,fold=k,model=model,order=str(o),error=str(e)))
 fits.sort(key=lambda x:(not x[0]['converged'],x[0]['bic'],x[0]['aic'])); h,f=fits[0]; search=time.perf_counter()-st
 for rank,(hh,ff) in enumerate(fits[:3],1):hh['rank']=rank
 return h,f,ex,search
