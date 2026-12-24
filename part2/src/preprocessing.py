import pandas as pd
import numpy as np
from config import B,X
D=pd.read_csv(B/'data/shared_cleaned_dataset.csv',parse_dates=['date']); assert (D.row_id==np.arange(len(D))).all()

def prepare(t):
 a=t.groupby('date')[['target']+X].mean().asfreq('D'); y=a.target; z=a[X]; med=z.median().fillna(0); sd=z.std().replace(0,1).fillna(1); z=pd.concat([(z.fillna(med)-med)/sd,z[['NO2','CO','O3']].isna().astype(float).add_suffix('_missing')],axis=1); z=z.loc[:,z.nunique()>1]
 return y,z
