"""Test B: is the load exogenous?
B1: does the danger of an attack depend on the response in the 2 s before (at equal X̂_pre)?
B2: correlation of DRF with the opponent's attacking strength measured in the OTHER matches.
A2: calibration of X̂ at team-match level. Outcome 24/11/2026: yes, the load sees the defence."""
from pathlib import Path
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--run", default=str(Path(__file__).resolve().parents[4] / "out" / "run"),
                 help="folder with frames.parquet, attacks_ranked.csv, team_match_scores.csv")
D = str(Path(_ap.parse_args().run)) + "/"
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from scipy import stats
t=pd.read_csv(D+'team_match_scores.csv'); a=pd.read_csv(D+'attacks_ranked.csv',low_memory=False)
print('== A2: calibration per team-match  X_mean ~ Xhat_mean')
m=smf.ols('X_mean ~ Xhat_mean',t).fit(); print('slope',round(m.params.Xhat_mean,2),'CI',m.conf_int().loc['Xhat_mean'].round(2).tolist(),'(1 = calibrated)')
print('R_frame_mean vs Xhat_mean rho', [round(x,3) for x in stats.spearmanr(t.R_frame_mean,t.Xhat_mean)])
print('\n== B1: does the danger of an attack depend on how you defended BEFORE?')
e=a.dropna(subset=['R_pre','Xhat_pre','danger_log']).copy()
for c in ['R_pre','Xhat_pre']: e[c+'_s']=(e[c]-e[c].mean())/e[c].std()
for et in ['off_ball_run','player_possession']:
  s=e[e.event_type==et]
  r=smf.ols('danger_log ~ Xhat_pre_s + R_pre_s + C(match_id)',s).fit(cov_type='cluster',cov_kwds={'groups':s.match_id})
  print(f'{et:18s} n={len(s)}  coef R_pre (per 1 SD) = {r.params.R_pre_s:+.3f}  p={r.pvalues.R_pre_s:.2g} | coef Xhat_pre = {r.params.Xhat_pre_s:+.3f}')
print('\n== B2: exogenous load = opponent attacking strength measured in the OTHER matches')
# attacking strength of team T in match m = mean danger_z of attacks T made in other matches
ev=a.dropna(subset=['danger_z'])
att=ev.groupby(['match_id','team_id']).danger_z.agg(['sum','count']).reset_index()
fr=pd.read_parquet(D+'frames.parquet',columns=['match_id','def_team','Xhat'])
# att team per match = the other team
opp={}
for mid,g in t.groupby('match_id'):
  teams=g.def_team.tolist()
  for d in teams: opp[(mid,d)]=[x for x in teams if x!=d][0]
t['opp']=[opp[(r.match_id,r.def_team)] for r in t.itertuples()]
xh=fr.groupby(['match_id','def_team']).Xhat.agg(['sum','count']).reset_index()  # Xhat when def_team defends -> opponent attacking
xh['opp']=[opp.get((r.match_id,r.def_team)) for r in xh.itertuples()]
rows=[]
for r in t.itertuples():
  o=att[(att.team_id==r.opp)&(att.match_id!=r.match_id)]
  x=xh[(xh.opp==r.opp)&(xh.match_id!=r.match_id)]
  rows.append(dict(opp_danger_other=o['sum'].sum()/o['count'].sum() if len(o) else np.nan,
                   opp_xhat_other=x['sum'].sum()/x['count'].sum() if len(x) else np.nan, n_other=len(o)))
t=pd.concat([t,pd.DataFrame(rows)],axis=1); tt=t.dropna(subset=['opp_danger_other'])
print('team-matches with the opponent seen in other matches:',len(tt))
print('shots conceded vs opp_danger_other: rho, p =', [round(float(x),3) for x in stats.spearmanr(tt.shots_conceded,tt.opp_danger_other)])
print('check: does external strength predict today\'s load?', [round(x,3) for x in stats.spearmanr(tt.opp_danger_other,tt.danger_z_mean)], [round(x,3) for x in stats.spearmanr(tt.opp_xhat_other,tt.Xhat_mean)])
for c in ['danger_z_mean','Xhat_mean','opp_danger_other','opp_xhat_other']:
  for mm in ['DRF','DRF_opt']:
    r,p=stats.spearmanr(tt[mm],tt[c]); print(f'{mm:8s} vs {c:17s} rho={r:+.2f} p={p:.3f}')
