import pandas as pd,numpy as np,pathlib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
import statsmodels.api as sm
import matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parent
f=pd.read_csv(P/'FDIC_Financials_2010_2025.csv',parse_dates=['REPDTE']); d=pd.read_csv(P/'download-data.csv',encoding='latin1'); d.columns=d.columns.str.strip(); d['closing']=pd.to_datetime(d['Closing Date'],format='%d-%b-%y'); print(f.shape,d.shape,d.closing.max())
f=f[f.REPDTE.dt.year.between(2010,2025)].merge(d[['Cert','closing']],left_on='CERT',right_on='Cert',how='left',validate='many_to_one'); days=(f.closing-f.REPDTE).dt.days; f['y']=days.between(1,365).astype(int); f['year']=f.REPDTE.dt.year; f['last']=f.groupby('CERT').REPDTE.transform('max'); f['exit_uncertain']=(f['last']<f.REPDTE+pd.Timedelta(days=365)) & (f['last']<f.REPDTE.max()) & (f.y==0); eligible=(f.REPDTE+pd.Timedelta(days=365)<=d.closing.max()) & (days.isna() | (days>0)) & (f.ASSET>0) & f.EQTOT.notna() & f.ROA.notna(); a=f[eligible].copy(); a['equity']=100*a.EQTOT/a.ASSET; a['logasset']=np.log(a.ASSET); print('cohort',len(a),a.y.sum(),a.CERT.nunique(),'uncertain',a.exit_uncertain.sum())
features=['equity','ROA','logasset']; tr=a[a.year<=2017]; te=a[a.year>=2019].copy(); p=tr.y.mean(); print('train/test',len(tr),tr.y.sum(),len(te),te.y.sum(),te.loc[te.y==1,'CERT'].nunique())
models={'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'Boosting':HistGradientBoostingClassifier(random_state=42)}
for k,m in models.items(): m.fit(tr[features],tr.y); te[k]=m.predict_proba(te[features])[:,1]
te['Baseline']=p; te['Zero']=0.; rows=[]
for label,g in [('Pooled',te),('2019–2024',te[te.year<=2024]),*list(te.groupby('year')),('Exit sensitivity',te[~te.exit_uncertain])]:
 for k in ['Baseline','Zero',*models]:
  rows.append(dict(period=label,model=k,n=len(g),positive=int(g.y.sum()),banks=g.CERT.nunique(),positive_banks=g.loc[g.y==1,'CERT'].nunique(),expected_historical=len(g)*p,mean_prediction=g[k].mean(),brier=brier_score_loss(g.y,g[k]),AP=average_precision_score(g.y,g[k]) if g.y.sum() else np.nan))
r=pd.DataFrame(rows); r.to_csv(P/'model_metrics.csv',index=False); print(r.to_string(index=False))
# Stable cluster sandwich: score sums by bank and inverse observed information.
from scipy.special import expit
X=sm.add_constant(tr[features]).to_numpy(); fit=sm.GLM(tr.y,X,family=sm.families.Binomial()).fit(); beta=np.asarray(fit.params); prob=expit(X@beta); bread=np.linalg.inv(X.T@((prob*(1-prob))[:,None]*X)); scores=pd.DataFrame(X*(tr.y.to_numpy()-prob)[:,None]).groupby(tr.CERT.to_numpy()).sum().to_numpy(); G=len(scores); N,K=X.shape; cov=bread@(scores.T@scores)@bread*G/(G-1)*(N-1)/(N-K); se=np.sqrt(np.diag(cov)); from scipy.stats import norm
pd.DataFrame({'coefficient':beta,'OR':np.exp(beta),'lower95':np.exp(beta-1.96*se),'upper95':np.exp(beta+1.96*se),'p':2*norm.sf(abs(beta/se))},index=['const',*features]).to_csv(P/'clustered_odds.csv')
rr=[]
for name,mask in [('Equity below 5%',a.equity<5),('Negative ROA',a.ROA<0),('Assets below $100m',a.ASSET<100000)]:
 for label,g in [('All',a),('2010–2014',a[a.year<=2014]),('2015–2019',a[a.year.between(2015,2019)]),('2020–2025',a[a.year>=2020])]:
  z=mask.loc[g.index].astype(int); mod=sm.OLS(g.y,sm.add_constant(z.rename('group'))).fit(cov_type='cluster',cov_kwds={'groups':g.CERT}); c=mod.conf_int().loc['group']; rr.append([name,label,int(z.sum()),int(g.y[z==1].sum()),int((1-z).sum()),int(g.y[z==0].sum()),mod.params['group'],c.iloc[0],c.iloc[1]])
pd.DataFrame(rr,columns=['indicator','period','n_exposed','positive_exposed','n_other','positive_other','risk_difference','lower95','upper95']).to_csv(P/'descriptive.csv',index=False)
# Proposal comparison, using the eligible retrospective cohort.
lo, hi = a.equity.quantile([0.25, 0.75])
low = a[a.equity <= lo]
high = a[a.equity >= hi]
quartiles = pd.DataFrame([
    {'group': 'Lowest quartile', 'cutoff_pct': lo, 'reports': len(low), 'positives': low.y.sum()},
    {'group': 'Highest quartile', 'cutoff_pct': hi, 'reports': len(high), 'positives': high.y.sum()},
])
quartiles['failure_rate'] = quartiles.positives / quartiles.reports
quartiles.to_csv(P/'equity_quartiles.csv', index=False)
extremes = pd.concat([low.assign(low_equity=1), high.assign(low_equity=0)])
comparison = sm.OLS(extremes.y, sm.add_constant(extremes.low_equity)).fit(
    cov_type='cluster', cov_kwds={'groups': extremes.CERT}
)
lower, upper = comparison.conf_int().loc['low_equity']
pd.DataFrame([{'risk_difference': comparison.params['low_equity'], 'lower95': lower,
               'upper95': upper}]).to_csv(P/'equity_quartile_difference.csv', index=False)
print(quartiles.to_string(index=False))
print('Equity quartile risk difference and bank-clustered interval:',
      comparison.params['low_equity'], lower, upper)

rng=np.random.default_rng(42); boot=[]
for k in models:
 g=te.assign(delta=(te[k]-te.y)**2-(p-te.y)**2).groupby('CERT').delta.agg(['sum','count']).to_numpy(); vals=[]
 for i in range(1000):
  s=g[rng.integers(len(g),size=len(g))].sum(axis=0); vals.append(s[0]/s[1])
 boot.append([k,np.mean((te[k]-te.y)**2-(p-te.y)**2),*np.quantile(vals,[.025,.975])])
pd.DataFrame(boot,columns=['model','delta_brier','lower95','upper95']).to_csv(P/'bootstrap.csv',index=False)
alerts=[]
for k in ['Baseline',*models]:
 sel=pd.concat([g.sort_values([k,'CERT'],ascending=[False,True]).head(int(np.ceil(len(g)*.01))) for _,g in te.groupby('REPDTE')]); alerts.append([k,len(sel),sel.y.sum(),sel.y.mean(),sel.y.sum()/te.y.sum()])
pd.DataFrame(alerts,columns=['model','alerts','positive_alerts','precision','recall']).to_csv(P/'alerts.csv',index=False)
pd.DataFrame([{'source_rows':len(f),'source_banks':f.CERT.nunique(),'duplicate_keys':f.duplicated(['CERT','REPDTE']).sum(),'missing_equity':f.EQTOT.isna().sum(),'nonpositive_equity':(f.EQTOT<=0).sum(),'incomplete_calendar':(f.REPDTE+pd.Timedelta(days=365)>d.closing.max()).sum(),'preliminary_positive':f.y.sum(),'cohort_rows':len(a),'cohort_positive':a.y.sum(),'cohort_banks':a.CERT.nunique(),'uncertain_exit_proxy_rows':a.exit_uncertain.sum()}]).to_csv(P/'audit.csv',index=False)
te[['CERT','REPDTE','y','exit_uncertain','Baseline','Logistic','Boosting']].to_csv(P/'holdout_predictions.csv',index=False)
g = te[te.year <= 2024].groupby('year').y.agg(['sum', 'count'])
g['expected'] = g['count'] * p
g.to_csv(P/'annual_counts.csv')
ax = g[['sum', 'expected']].rename(
    columns={'sum': 'Observed', 'expected': 'Earlier-rate expected'}
).plot.bar(figsize=(10, 4.5), rot=0)
ax.bar_label(ax.containers[0], fmt='%.0f', padding=3)
ax.bar_label(ax.containers[1], fmt='%.1f', padding=3)
ax.set_ylim(0, g.expected.max() * 1.25)
ax.legend(loc='upper right')
ax.set_ylabel('Quarterly reports')
ax.set_xlabel('Report year')
ax.set_title('Observed vs expected failure-related reports')
plt.tight_layout()
plt.savefig(P/'annual_chart.png', dpi=180)
plt.close()

from sklearn.metrics import precision_recall_curve
figdir=P/'figures'; figdir.mkdir(exist_ok=True)
def save(name):
 plt.tight_layout(); plt.savefig(figdir/(name+'.png'),dpi=200,bbox_inches='tight'); plt.close()
assert (len(a),a.y.sum(),len(tr),tr.y.sum(),len(te),te.y.sum())==(367475,1109,218386,1041,126856,62)
assert tr.REPDTE.max()+pd.Timedelta(days=365)<te.REPDTE.min()
assert not a.duplicated(['CERT','REPDTE']).any()
assert np.isclose((62*(1-p)**2+(len(te)-62)*p*p)/len(te),r.loc[(r.period=='Pooled')&(r.model=='Baseline'),'brier'].iloc[0])
assert (g['sum']<g['expected']).all()
import shutil
shutil.copy(P/'annual_chart.png',figdir/'01_annual_counts.png')
bars = plt.bar(['Observed', 'Historical expected'], [g['sum'].mean(), g.expected.mean()])
plt.bar_label(bars, fmt='%.2f', padding=4)
plt.ylim(0, g.expected.mean() * 1.18)
plt.ylabel('Reports per year')
plt.title('2019–2024: observed versus expected')
save('02_executive_comparison')

for i, (name, mask) in enumerate([
    ('Equity below 5%', a.equity < 5),
    ('Negative ROA', a.ROA < 0),
    ('Assets below $100m', a.ASSET < 100000),
], 3):
    values = [100 * a.loc[mask, 'y'].mean(), 100 * a.loc[~mask, 'y'].mean()]
    bars = plt.bar([name, 'Other reports'], values)
    plt.bar_label(bars, labels=[f'{value:.3f}%' for value in values], padding=4)
    plt.ylim(0, max(values) * 1.18)
    plt.ylabel('Failure-related reports (%)')
    plt.title(name)
    save(f'0{i}_descriptive')

po = r[r.period == 'Pooled']
bars = plt.bar(po.model, po.brier)
plt.bar_label(bars, fmt='%.6f', padding=4)
plt.ylim(0, po.brier.max() * 1.18)
plt.ylabel('Brier score (lower is better)')
plt.title('Pooled retrospective holdout')
save('06_brier')

for k in ['Logistic','Boosting']:
 precision,recall,_=precision_recall_curve(te.y,te[k]); plt.step(recall,precision,where='post',label=k)
plt.axhline(te.y.mean(),linestyle='--',label='Prevalence'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); save('07_precision_recall')
for k in ['Baseline','Logistic','Boosting']:
 z=r[(r.model==k)&r.period.astype(str).str.fullmatch(r'\d{4}')]; plt.plot(z.period.astype(str),z.brier,marker='o',label=k)
plt.legend(); plt.ylabel('Brier score'); plt.xlabel('Report year (2025 partial)'); save('08_annual_brier')
for k in ['Baseline','Logistic','Boosting']:
 z=te.groupby('year')[k].mean(); plt.plot(z.index,z*100,marker='o',label=k)
plt.plot(te.groupby('year').y.mean()*100,marker='o',label='Observed'); plt.legend(); plt.ylabel('Mean probability / observed rate (%)'); plt.title('Annual calibration (2025 partial)'); save('09_calibration')
o=pd.read_csv(P/'clustered_odds.csv').iloc[1:]; plt.errorbar(o.OR,range(len(o)),xerr=[o.OR-o.lower95,o.upper95-o.OR],fmt='o'); plt.yticks(range(len(o)),['Equity / assets (pp)','ROA (pp)','Log assets']); plt.axvline(1,linestyle='--'); plt.xscale('log'); plt.xlabel('Adjusted odds ratio, bank-clustered 95% CI'); save('10_adjusted_odds')
print('ALL ARITHMETIC AND COHORT ASSERTIONS PASSED')
