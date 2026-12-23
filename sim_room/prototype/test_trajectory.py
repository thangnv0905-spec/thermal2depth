"""End to end: circle -> thermal frames -> network depth -> frame-to-keyframe projective point-to-plane ICP."""
import sys,os,cv2,numpy as np,torch
P=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.dirname(os.path.dirname(P)); sys.path[:0]=[P,REPO+'/ros2_ws/src/thermal_depth_sim']
import room; from thermal_depth_sim import core
K=core.scale_intrinsics(room.K,(512,640),(256,320)); H,W=256,320; D='cuda'
fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
v,u=torch.meshgrid(torch.arange(H,device=D).double(),torch.arange(W,device=D).double(),indexing='ij')
ray=torch.stack([(u-cx)/fx,(v-cy)/fy,torch.ones_like(u)],-1)
def maps(d):
    d=torch.tensor(cv2.bilateralFilter(d.astype(np.float32),5,.1,3),device=D).double(); X=ray*d[...,None]
    n=torch.zeros_like(X); s=3
    a=X[s:-s,2*s:]-X[s:-s,:-2*s]; b=X[2*s:,s:-s]-X[:-2*s,s:-s]; c=torch.linalg.cross(b,a); n[s:-s,s:-s]=c/(c.norm(dim=-1,keepdim=True)+1e-9)
    jump=torch.zeros_like(d,dtype=torch.bool); jump[s:-s,s:-s]=(a.norm(dim=-1)<.35*d[s:-s,s:-s])&(b.norm(dim=-1)<.35*d[s:-s,s:-s])
    return X,n,jump&(d>.3)&(d<5.)
def expm(x):
    w=x[:3]; th=np.linalg.norm(w); T=np.eye(4); k=w/(th+1e-12); S=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    T[:3,:3]=np.eye(3)+np.sin(th)*S+(1-np.cos(th))*S@S; T[:3,3]=x[3:]; return T
def icp(src,kf,T):
    X,_,m=src; Y,N,mk=kf; st=2; X=X[::st,::st][m[::st,::st]]
    for corr,it in((.3,8),(.12,12)):
        for _ in range(it):
            R=torch.tensor(T[:3,:3],device=D); p=X@R.T+torch.tensor(T[:3,3],device=D)
            uu=(p[:,0]/p[:,2]*fx+cx).round().long(); vv=(p[:,1]/p[:,2]*fy+cy).round().long()
            ok=(p[:,2]>.1)&(uu>=0)&(uu<W)&(vv>=0)&(vv<H); p=p[ok]; uu=uu[ok]; vv=vv[ok]
            q=Y[vv,uu]; n=N[vv,uu]; g=mk[vv,uu]&((p-q).norm(dim=-1)<corr); p,q,n=p[g],q[g],n[g]
            r=((q-p)*n).sum(-1); w=(1-(r/corr)**2).clamp(0)**2
            J=torch.cat([torch.linalg.cross(p,n),n],-1); A=(J*w[:,None]).T@J; b=(J*w[:,None]).T@r
            x=np.linalg.solve(A.cpu().numpy()+1e-3*np.eye(6),b.cpu().numpy()); T=expm(x)@T
            if np.linalg.norm(x)<1e-5: break
    return T
def ang(R): return np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))
def odo(depths,T0):
    kfp=T0; kf=maps(depths[0]); out=[T0]; pose=T0; vel=np.eye(4)
    for d in depths[1:]:
        s=maps(d); rel=icp(s,kf,np.linalg.inv(kfp)@pose@vel); new=kfp@rel; st=np.linalg.inv(pose)@new
        if np.linalg.norm(st[:3,3])>.15 or ang(st[:3,:3])>10 or not np.isfinite(new).all(): new=pose; vel=np.eye(4); kf,kfp=s,new
        else: vel=st
        pose=new; out.append(pose); rel=np.linalg.inv(kfp)@pose
        if np.linalg.norm(rel[:3,3])>.3 or ang(rel[:3,:3])>8: kf,kfp=s,pose
    return np.array(out)
est=core.DepthEstimator(REPO,REPO+'/checkpoints/eff_liq_rat_64/best_model_ema.pt')
def run(name,Ts,seed=0,base=5500.):
    B=room.scene(seed); cam=room.Camera(base=base); est.reset(); g,p,ar=[],[],[]
    for T in Ts:
        t,app=room.render(T,B); _,d=est.step(core.normalize_thermal(cam(app),H,W)); gt=cv2.resize(t.cpu().numpy(),(W,H),interpolation=cv2.INTER_NEAREST)
        g.append(gt); p.append(d); ar.append(core.depth_metrics(gt,d)['abs_rel'])
    G=np.array(Ts); L=np.linalg.norm(np.diff(G[:,:3,3],axis=0),axis=1).sum(); res={}
    for lab,ds in(('GT depth',g),('network',p)):
        E=odo(ds,Ts[0]); e=np.linalg.norm(E[:,:3,3]-G[:,:3,3],axis=1); res[lab]=E
        print(f'{name:14s} {lab:9s} len {L:.1f} m AbsRel {np.mean(ar):.3f} ATE {np.sqrt((e**2).mean()):.3f} m end {e[-1]:.2f} m rot {ang(G[-1,:3,:3].T@E[-1,:3,:3]):.1f} deg',flush=True)
    return G,res
def draw(items):
    ims=[]
    for name,(G,res) in items:
        im=np.full((460,460,3),255,np.uint8); f=lambda P:np.stack([230+P[:,0]*75,230-P[:,1]*75],1).round().astype(int)
        for P_,c in((G,(200,80,0)),(res['GT depth'],(170,170,170)),(res['network'],(0,0,220))): cv2.polylines(im,[f(P_[:,:3,3]).reshape(-1,1,2)],False,c,2,cv2.LINE_AA)
        cv2.putText(im,name+' blue=GT red=net grey=ICP w/ GT depth',(6,18),0,.4,(0,0,0),1,cv2.LINE_AA); ims.append(im)
    cv2.imwrite(P+'/trajectory_test.jpg',np.hstack(ims))
n=600
line=[room.look([-2+2.6*(1-np.cos(4*np.pi*k/(n-1)))/2,0.9,1.2],0.0,-.14) for k in range(n)]
c=[]
for k in range(n):
    a=2*np.pi*k/(n-1); c.append(room.look([1.5*np.cos(a),1.3*np.sin(a),1.2],.5*np.sin(a)+.3,-.14))   # circle, heading nearly fixed (handheld style)
draw([('circle_tangent',run('circle_tangent',room.loop(n))),('circle_fixed',run('circle_fixed',c)),('line',run('line',line))])
