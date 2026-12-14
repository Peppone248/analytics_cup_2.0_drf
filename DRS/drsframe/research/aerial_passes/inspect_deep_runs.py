import numpy as np, pandas as pd
from drsframe.build import load_state
a=pd.read_csv('/home/claude/run_air/attacks_ranked.csv',low_memory=False)
tot=[];beh=[]
for mid in sorted(a.match_id.unique()):
    sa=load_state(f'/home/claude/cache_air/{mid}_state.npz'); sg=load_state(f'/home/claude/cache_ground/{mid}_state.npz')
    valid=(sa.Aid>=0)&~sa.Agk
    d=sg.cover-sa.cover
    tot.append(pd.DataFrame({'air':sa.air_mode[valid],'d':d[valid],'cg':sg.cover[valid]}))
    pos={f:i for i,f in enumerate(sa.frame)}
    for r in a[(a.match_id==mid)&(a.event_type=='off_ball_run')&(a.event_subtype.isin(['behind','cross_receiver','run_ahead_of_the_ball']))].itertuples():
        for f in range(int(r.frame_start),int(r.frame_end)+1):
            i=pos.get(f)
            if i is None: continue
            s=np.where(sa.Aid[i]==r.player_id)[0]
            if len(s)==0: continue
            s=s[0]
            beh.append(dict(sub=r.event_subtype,air=sa.air_mode[i,s],cg=sg.cover[i,s],ca=sa.cover[i,s],
              runner_x=sa.A[i,s,0],line=np.nanmax(np.where(sa.Dgk[i],np.nan,sa.D[i,:,0])),ball_x=sa.ball[i,0],dist=np.linalg.norm(sa.A[i,s]-sa.ball[i,:2]),carrier=sa.carrier[i]>=0))
T=pd.concat(tot); B=pd.DataFrame(beh)
print('all options: share in aerial mode',T.air.mean().round(3),' mean coverage drop',T.d.mean().round(4),' mean drop when aerial',T[T.air].d.mean().round(3))
B['beyond_line']=B.runner_x>B.line-1
print('frames of deep runs:',len(B))
print(B.groupby('sub')[['air','cg','ca']].mean().round(3))
print(B.groupby('beyond_line')[['air','cg','ca']].mean().round(3), B.beyond_line.mean().round(3))
print('with carrier', B.groupby('carrier')[['air','cg','ca']].mean().round(3))
B['dbin']=pd.cut(B.dist,[0,10,20,30,40,60])
print(B.groupby('dbin',observed=True)[['air','cg','ca']].mean().round(3))
