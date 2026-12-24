import json
from config import B
from preprocessing import D
from evaluation import evaluate
def learning_curve():
 for frac in [.1,.25,.5,.75,1]:
  f=json.load(open(B/'data/folds_temporal.json'))[-1];t=D.iloc[f['train_indices']];v=D.iloc[f['validation_indices']];dates=sorted(t.date.unique());evaluate(t[t.date.isin(dates[:max(1,int(len(dates)*frac))])],v,'learning',frac)
