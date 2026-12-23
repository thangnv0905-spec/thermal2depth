"""Prototype: ray-cast thermal room -> 14-bit frames + exact depth."""
import numpy as np, torch
D='cuda'
K=np.array([[470.,0,314.],[0,470.,256.],[0,0,1]])  # 640x512, from cam_T.txt values in ros2_ws/README (x2)
W,H=640,512
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
# boxes: centre xyz, size, yaw(deg), temperature C
ROOM=(np.array([-4.5,-3.5,0.]),np.array([4.5,3.5,3.0]))
def scene(seed=0):
    r=np.random.default_rng(seed)
    b=[]
    spec=[(2.6,1.2,.5,.5,1.3,10,21.2),(2.8,-.2,.6,.45,.8,-15,21.5),(2.2,-1.5,.45,.45,1.5,25,20.9),(.9,2.4,.8,.5,.7,5,21.3),
          (-.6,2.6,.5,.5,1.2,-20,21.1),(-2.6,2.2,.6,.6,.9,30,21.6),(-3.2,.6,.5,.7,1.4,0,21.0),(-2.9,-1.4,.7,.5,.75,-10,21.4),
          (-1.2,-2.5,.5,.5,1.1,15,21.2),(.7,-2.6,.9,.5,.6,-5,21.5),(3.5,2.5,.5,.5,1.7,0,21.0),(0.1,.1,.4,.4,.5,40,21.3),
          (1.9,2.0,.16,.16,.35,0,38.),(-1.9,-2.1,.2,.2,.4,20,34.)]
    for x,y,sx,sy,h,yaw,T in spec: b.append((np.array([x,y,h/2]),np.array([sx,sy,h]),np.radians(yaw),T))
    return b
def hash_noise(p,seed):
    q=torch.floor(p).long(); f=p-q; f=f*f*(3-2*f)
    def h(i): 
        n=(i[...,0]*374761393+i[...,1]*668265263+i[...,2]*2147483647+seed*1274126177)&0xffffffff
        n=((n^(n>>13))*1274126177)&0xffffffff; return ((n^(n>>16))&0xffff).float()/65535
    o=0
    for a in(0,1):
     for b in(0,1):
      for c in(0,1):
        w=(f[...,0] if a else 1-f[...,0])*(f[...,1] if b else 1-f[...,1])*(f[...,2] if c else 1-f[...,2])
        o=o+w*h(q+torch.tensor([a,b,c],device=p.device))
    return o*2-1
def render(T,boxes,ss=1):
    v,u=torch.meshgrid(torch.arange(H,device=D)+.0,torch.arange(W,device=D)+.0,indexing='ij')
    d=torch.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],torch.ones_like(u)],-1)
    R=torch.tensor(T[:3,:3],device=D).float(); o=torch.tensor(T[:3,3],device=D).float()
    dw=d@R.T; dw=torch.where(dw.abs()<1e-7,torch.full_like(dw,1e-7),dw)
    lo,hi=[torch.tensor(x,device=D).float() for x in ROOM]
    tt=torch.where(dw>0,(hi-o)/dw,(lo-o)/dw); t,ax=tt.min(-1)
    n=torch.zeros_like(dw).scatter_(-1,ax[...,None],-torch.sign(dw.gather(-1,ax[...,None])))
    p=o+dw*t[...,None]
    temp=torch.full_like(t,20.6)
    temp=torch.where(ax==2,torch.where(dw[...,2]<0,torch.full_like(t,21.0),torch.full_like(t,20.3)),temp)
    # skirting board (cold strip), window wall (warm striped) on +y, ceiling lamps
    wall=ax!=2
    temp=torch.where(wall&(p[...,2]<.12),torch.full_like(t,20.0),temp)
    win=(ax==1)&(p[...,1]>0)&(p[...,2]>1.0)&(p[...,2]<2.5)&((p[...,0]/1.5)%1>.25)
    temp=torch.where(win,24.5+0.9*torch.sin(p[...,2]*22)+.5*torch.sin(p[...,0]*30),temp)
    lamp=(ax==2)&(dw[...,2]>0)&((((p[...,0]+4.5)%2.2)-1.1).pow(2)+(((p[...,1]+3.5)%2.2)-1.1).pow(2)<.01)
    temp=torch.where(lamp,torch.full_like(t,30.),temp)
    oid=ax.clone()
    # contact warming / AO
    dfloor=p[...,2]
    temp=temp+torch.where(wall,0.25*(p[...,2]/3-.5),torch.zeros_like(t))
    for i,(c,s,yaw,Tb) in enumerate(boxes):
        Rb=torch.tensor(Rz(-yaw),device=D).float(); ob=Rb@(o-torch.tensor(c,device=D).float()); db=dw@Rb.T
        hs=torch.tensor(s/2,device=D).float()
        t1=(-hs-ob)/db; t2=(hs-ob)/db; tn,axb=torch.minimum(t1,t2).max(-1); tf=torch.maximum(t1,t2).min(-1).values
        hit=(tn<tf)&(tn>.05)&(tn<t)
        nb=torch.zeros_like(dw).scatter_(-1,axb[...,None],-torch.sign(db.gather(-1,axb[...,None])))
        t=torch.where(hit,tn,t); n=torch.where(hit[...,None],nb@Rb,n); p=o+dw*t[...,None]
        face=(axb*2+(nb.sum(-1)>0)).float()*.12-.3
        zz=p[...,2]/float(s[2])
        temp=torch.where(hit,Tb+face+0.3*(zz-.5),temp); oid=torch.where(hit,10+i,oid)
    temp=temp+.12*hash_noise(p*3+50,1)+.06*hash_noise(p*14+90,2)
    dn=dw/dw.norm(dim=-1,keepdim=True); cosi=(-(dn*n).sum(-1)).clamp(0,1)
    em=.95*(1-(1-cosi)**5)
    app=em*temp+(1-em)*20.3
    return t, app      # t along z=1 ray = z-depth
class Camera:
    """Boson-like: 14 bit, gain counts/C, NETD, PSF, fixed-pattern noise, drift."""
    def __init__(s,base=6250.,gain=38.,netd=.05,psf=.9,fpn=.03,drift=0.,seed=0):
        s.__dict__.update(locals()); g=torch.Generator(D).manual_seed(seed); s.g=g
        s.f=torch.randn(1,W,device=D,generator=g)*fpn*.6+torch.randn(H,W,device=D,generator=g)*fpn*.6; s.o=0.
    def __call__(s,app,ref=20.8):
        k=torch.arange(-3,4,device=D).float(); k=torch.exp(-k**2/(2*s.psf**2)); k/=k.sum()
        x=torch.nn.functional.pad(app[None,None],(3,3,3,3),mode='replicate')
        x=torch.nn.functional.conv2d(torch.nn.functional.conv2d(x,k[None,None,None]),k[None,None,:,None])[0,0]
        s.o+=s.drift*float(torch.randn((),device=D,generator=s.g))
        x=x+s.f+torch.randn(x.shape,device=D,generator=s.g)*s.netd
        return (s.base+s.o+s.gain*(x-ref)).clamp(0,16383).round().cpu().numpy().astype(np.uint16)
def look(pos,yaw,pitch):  # world z up; optical x right y down z fwd
    f=np.array([np.cos(yaw)*np.cos(pitch),np.sin(yaw)*np.cos(pitch),np.sin(pitch)]); r=np.array([np.sin(yaw),-np.cos(yaw),0.])
    T=np.eye(4); T[:3,0]=r; T[:3,1]=np.cross(f,r); T[:3,2]=f; T[:3,3]=pos; return T
def loop(n,rad=1.4,h=1.2,pitch=-8):   # closed ellipse, camera looks along a slowly turning heading (tangent + inward)
    out=[]
    for k in range(n):
        a=2*np.pi*k/(n-1); out.append(look([1.5*rad*np.cos(a)*.9,rad*np.sin(a)*.9,h+.06*np.sin(3*a)],a+np.pi/2+.25,np.radians(pitch)))
    return out
