import sys,os,cv2,numpy as np,torch
P=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.dirname(os.path.dirname(P)); sys.path[:0]=[P,REPO+'/ros2_ws/src/thermal_depth_sim']
import room; from thermal_depth_sim import core
est=core.DepthEstimator(REPO,REPO+'/checkpoints/eff_liq_rat_64/best_model_ema.pt')
B=room.scene(); Ts=room.loop(600)
rows=[]
for name,kw in [('base6250_g38',{}),('g80',dict(gain=80.)),('g150',dict(gain=150.)),('b5500_g38',dict(base=5500.)),('b7500_g38',dict(base=7500.)),('clean',dict(netd=0.,fpn=0.))]:
    cam=room.Camera(**kw); est.reset(); ms=[]
    for k in range(0,600,75):
        est.reset()
        for j in range(max(0,k-4),k+1):
            t,app=room.render(Ts[j],B); raw=cam(app); ref,d=est.step(core.normalize_thermal(raw,256,320))
        gt=cv2.resize(t.cpu().numpy(),(320,256),interpolation=cv2.INTER_NEAREST)
        m=core.depth_metrics(gt,d); s=float(np.median(gt)/np.median(d)); ms.append([m['abs_rel'],m['rmse'],m['delta1'],s])
        if name in('base6250_g38','g80'):
            th=cv2.cvtColor(core.to_u8_percentile(cv2.resize(raw,(320,256)).astype(float)),cv2.COLOR_GRAY2BGR)
            rows.append((name,np.hstack([th,core.colorize_depth(gt,.5,8),core.colorize_depth(d,.5,8)])))
    a=np.array(ms); print(name,'AbsRel %.3f RMSE %.2f d1 %.3f | median scale gt/pred %s'%(*a.mean(0)[:3],np.round(a[:,3],2)),raw.min(),raw.max(),raw.std().round(1),flush=True)
L=np.vstack([r for n,r in rows if n=='base6250_g38'][:6]); R=np.vstack([r for n,r in rows if n=='g80'][:6])
cv2.imwrite(P+'/depth_test.jpg',cv2.resize(np.hstack([L,R]),None,fx=.75,fy=.75))
