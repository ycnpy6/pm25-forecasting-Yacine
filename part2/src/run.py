import json
from config import B,R
from preprocessing import D
from evaluation import evaluate
from robustness import learning_curve
from visualization import consolidate
def main():
 dev=D[D.set!='test'];dev.describe().T.assign(missing=dev.isna().sum()).to_csv(R/'Exploratory_Data.csv')
 for scheme in ['temporal','spatial','standard']:
  for f in json.load(open(B/'data'/f'folds_{scheme}.json')):
   t=D.iloc[f['train_indices']];v=D.iloc[f['validation_indices']];assert not set(t.row_id)&set(v.row_id);assert not (t.set=='test').any() and not (v.set=='test').any()
   if scheme=='temporal':assert t.date.max()<v.date.min()
   if scheme=='spatial':assert not set(t.id)&set(v.id)
   evaluate(t,v,scheme,f['fold'])
 learning_curve()
 evaluate(dev,D[D.set=="test"],"test",0)
 consolidate()
 from stats_tests import run as statistical_tests
 statistical_tests()
 from report_builder import build
 build()
if __name__=="__main__":main()
