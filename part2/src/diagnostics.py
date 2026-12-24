from pathlib import Path
import json,time,warnings
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,pacf
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
warnings.filterwarnings('ignore')
from config import R
def diagnose(y,scheme,k,DI):
 dy=y.diff(); r=dy.corr(dy.shift(7)); n=(dy.notna()&dy.shift(7).notna()).sum(); weekly=bool(n>=40 and r>max(.15,1.96/np.sqrt(n))); seg=max((g.dropna() for _,g in y.groupby(y.isna().cumsum())),key=len); DI.append(dict(scheme=scheme,fold=k,lag7=y.corr(y.shift(7)),differenced_lag7=r,pairs=n,weekly=weekly,adf_p=adfuller(seg)[1] if len(seg)>20 else np.nan))
 if scheme=='temporal' and k==0:
  plt.figure();plt.bar(range(1,29),[y.corr(y.shift(i)) for i in range(1,29)]);plt.title('Training calendar-day ACF');plt.savefig(R/'figures/acf.png');plt.close()
  if len(seg)>20:
   plt.figure();plt.stem(pacf(seg,nlags=min(14,len(seg)//2-1)));plt.title('PACF: complete training segment');plt.savefig(R/'figures/pacf.png');plt.close()
 return weekly
