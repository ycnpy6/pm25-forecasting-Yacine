from config import B,R
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

def build():
    m=pd.read_csv(R/'results.csv'); summary=pd.read_csv(R/'summary.csv'); diag=pd.read_csv(R/'Exploratory_temporal.csv'); styles=getSampleStyleSheet(); story=[]
    def p(t): story.append(Paragraph(t,styles['BodyText'])); story.append(Spacer(1,9))
    def h(t): story.append(Paragraph(t,styles['Heading1']))
    def table(rows):
        t=Table(rows,repeatRows=1); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17354b')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTSIZE',(0,0),(-1,-1),9),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.whitesmoke,colors.white]),('BOTTOMPADDING',(0,0),(-1,-1),7)])); story.append(t)
    def fig(name):
        story.append(Image(str(R/'figures'/name),width=360,height=270))
    h('PM2.5 forecasting | Part 2'); p('SARIMA and SARIMAX — regional daily baseline. Master 1, 2026–2027. Experimental report based on the supplied cleaned dataset and official folds.')
    h('1. Experimental protocol'); p('Daily training-station averages are modeled on a regular calendar. Missing targets remain missing in the state-space model. Eight external predictors are scaled using training statistics. Future exogenous inputs use training-only monthly climatologies. Five temporal, five spatial and five standard folds are evaluated; the final test is excluded from tuning. Spatial and standard scores are retrospective, not future forecasts.')
    p('Seven nonseasonal candidate orders are compared using BIC, with AIC as tie-breaker and convergence preferred. Weekly candidates are allowed only when the positive lag-7 correlation of first differences exceeds 0.15 and the approximate white-noise threshold. Top three orders are recorded.')
    h('2. Results'); rows=[['Scheme','Model','RMSE','MAE','R²']];
    for (scheme,model),g in m[m.scheme!='learning'].groupby(['scheme','model']): rows.append([scheme,model,*[f'{g[x].mean():.4f}' for x in ['rmse','mae','r2']]])
    table(rows); p('Temporal mean RMSE is the primary comparison. SARIMAX has a marginal advantage in the recorded temporal runs, but SARIMA has lower final test RMSE. Negative test R² indicates that neither model beats the test-mean reference under this metric. No significance claim is justified.')
    story.append(PageBreak()); h('3. Diagnostics'); p(f'Weekly seasonality supported in {int(diag.weekly.sum())} of {len(diag)} diagnostic runs. The weekly period is therefore not imposed in the recorded fits. ADF and PACF use the longest uninterrupted training segment.'); fig('acf.png'); fig('pacf.png')
    story.append(PageBreak()); h('4. Validation and uncertainty'); rows=[['Scheme','Model','RMSE SD','95% CI low','95% CI high']];
    for _,r in summary[(summary.metric=='rmse') & (summary.scheme!='test')].iterrows(): rows.append([r.scheme,r.model,*[f'{r[x]:.3f}' for x in ['std','ci_low','ci_high']]])
    table(rows); p('Bootstrap intervals resample fold metrics (seed 42); with five dependent folds these are descriptive, not formal independent-sample inference.'); fig('comparison.png'); h('5. Learning curve'); p('Training prefixes vary the amount of data and the forecast horizon simultaneously; the curve is not a controlled sample-size experiment.'); fig('learning_curve.png')
    for model in ['SARIMA','SARIMAX']:
        story.append(PageBreak()); h('6. Final test — '+model); fig(model+'_test.png'); fig(model+'_residuals.png'); p('The forecast is regional and assigned to each station on the corresponding date. Residual plot shows training residuals, not held-out errors.')
    story.append(PageBreak()); h('7. Limitations and conclusion'); p('This is a regional baseline, not station-specific modeling. The candidate grid is reduced; explicit local hyperparameter perturbation experiments are not included. Formal statistical testing, explainability and ablation belong to the next phase. The supplied results are from the original executed pipeline; the modular refactor preserves its logic. The Windows Python 3.14 environment has not been verified.'); p('The full regional run scored all '+str(int(m.n_scored.sum()))+' evaluation rows across repeated schemes and models. These are not unique observations. See the CSV files for fold-level results, predictions, candidate orders and station/month error summaries.'); (B/'report').mkdir(exist_ok=True); SimpleDocTemplate(str(B/'report/Part2_Report.pdf'),pagesize=A4).build(story)
if __name__=='__main__': build()
