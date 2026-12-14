"""Test C: fatigue / siege within the match.
R per minute ~ load of the previous 10' + placebo load of the next 10' + X̂ now + minute,
team-half fixed effect, errors clustered by match. Outcome 24/11/2026: null."""
from pathlib import Path
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--run", default=str(Path(__file__).resolve().parents[4] / "out" / "run"),
                 help="folder with frames.parquet, attacks_ranked.csv, team_match_scores.csv")
D = str(Path(_ap.parse_args().run)) + "/"
import pandas as pd, numpy as np, statsmodels.formula.api as smf
f=pd.read_parquet(D+'frames.parquet',columns=['match_id','def_team','period','t_s','X','Xhat','R','R_opt'])
f['minute']=(f.t_s//60).astype(int)
# per minute and defending team
b=f.groupby(['match_id','period','minute','def_team']).agg(R=('R','mean'),R_opt=('R_opt','mean'),Xhat=('Xhat','mean'),Xhat_sum=('Xhat','sum'),n=('R','size')).reset_index()
# full minutes x team grid to compute the cumulative load (minutes without defending = 0)
out=[]
for (mid,per),g in b.groupby(['match_id','period']):
  mins=np.arange(g.minute.min(),g.minute.max()+1)
  for d,gd in g.groupby('def_team'):
    s=gd.set_index('minute').reindex(mins)
    load=s.Xhat_sum.fillna(0).to_numpy(); nfr=s.n.fillna(0).to_numpy()
    for i,mn in enumerate(mins):
      if np.isnan(s.R.iloc[i]) or s.n.iloc[i]<100: continue
      if i<10 or i+10>=len(mins): continue
      out.append(dict(match_id=mid,period=per,def_team=d,minute=mn,R=s.R.iloc[i],R_opt=s.R_opt.iloc[i],Xhat_now=s.Xhat.iloc[i],n=s.n.iloc[i],
        load_prev=load[i-10:i].sum(),load_next=load[i+1:i+11].sum(),
        def_time_prev=nfr[i-10:i].sum()/6000,def_time_next=nfr[i+1:i+11].sum()/6000))
o=pd.DataFrame(out); o['tm']=o.match_id.astype(str)+'_'+o.def_team.astype(str)+'_'+o.period.astype(str)
for c in ['load_prev','load_next','def_time_prev','def_time_next','Xhat_now']: o[c+'_s']=(o[c]-o[c].mean())/o[c].std()
sdR=o.R.std(); o['Rz']=o.R/sdR; o['Roz']=o.R_opt/o.R_opt.std()
print('usable minutes',len(o),'team-halves',o.tm.nunique())
for y in ['Rz','Roz']:
  for spec in ['load_prev_s + load_next_s','def_time_prev_s + def_time_next_s']:
    m=smf.wls(f'{y} ~ {spec} + Xhat_now_s + minute + C(tm)',o,weights=o.n).fit(cov_type='cluster',cov_kwds={'groups':o.match_id})
    terms=spec.split(' + ')
    print(f'{y:4s} | '+' | '.join(f'{k}: {m.params[k]:+.3f} [{m.conf_int().loc[k,0]:+.3f},{m.conf_int().loc[k,1]:+.3f}] p={m.pvalues[k]:.2f}' for k in terms+['minute']))
