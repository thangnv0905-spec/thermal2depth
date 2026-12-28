"""Same sensor measurements on real and simulated sequences (used to fit sim_room/camera.yaml).

  python sim_room/compare_camera.py                                   # all real sequences
  python sim_room/compare_camera.py ~/datasets/sim_dataset/*_a        # simulated ones

temporal: frame-to-frame noise in flat areas (counts); spatial: fine-scale variation in the flattest areas;
fixed: pattern that stays on the sensor; edge: steepest pixel step / whole edge (lower = blurrier).
"""
import cv2,glob,os,sys,numpy as np
from multiprocessing import Pool
cv2.setNumThreads(1)
def blocks(x,b=16):
    H,W=x.shape;H-=H%b;W-=W%b;return x[:H,:W].reshape(H//b,b,W//b,b).transpose(0,2,1,3).reshape(-1,b,b)
def job(d):
    d=os.path.expanduser(d)
    N=len(glob.glob(d+'/Thermal/*.png'));T=[];C=[];F=[];Sg=[];E=[];n_nuc=0
    for i in np.linspace(3,N-4,60).astype(int):
        r=[cv2.imread(f'{d}/Thermal/{i+j}.png',-1) for j in range(3)]
        if any(x is None for x in r): continue
        u=[r[0].astype(np.float32)]
        for x in r[1:]:
            if (x!=u[-1]).mean()>.1:u.append(x.astype(np.float32))
        x=u[0];g=cv2.GaussianBlur(x,(0,0),2.5);hp=x-g;F.append(np.clip(hp,-4,4))
        bs=blocks(hp);s=bs.std((1,2));Sg.append(np.percentile(s,5))
        if len(u)>1:
            D=u[1]-u[0];D=D-cv2.GaussianBlur(D,(0,0),4);B=blocks(D);s=B.std((1,2));k=np.argsort(s)[:max(3,len(s)//20)];q=B[k]
            T.append(np.median(s[k])/np.sqrt(2));C.append(np.mean(q[:,:,1:]*q[:,:,:-1])/np.mean(q*q))
        gx=np.abs(cv2.Sobel(x,cv2.CV_32F,1,0,ksize=1));w=np.abs(x[:,5:]-x[:,:-5]);yy,xx=np.where(w>max(np.percentile(w,99),15))
        if len(yy)>20:E.append(np.median(np.max(np.abs(np.stack([x[yy,xx+j+1]-x[yy,xx+j] for j in range(5)])),0)/w[yy,xx]))
    M=np.mean(F,0);M=M-cv2.GaussianBlur(M,(0,0),2.5)
    return os.path.basename(d.rstrip('/')),np.percentile(T,25) if T else np.nan,np.median(C) if C else np.nan,np.median(Sg),np.median(blocks(M).std((1,2))),np.median(E) if E else np.nan
if __name__=='__main__':
    R=os.path.expanduser('~/datasets/thermal-to-depth/dataset/train/')
    ds=sys.argv[1:] or sorted(x for x in glob.glob(R+'*/') if os.path.isdir(x+'Thermal'))
    with Pool(4) as p: rs=p.map(job,ds,1)
    print('%-28s temporal  lag1corr  spatial_flat  fixed  edge'%'seq')
    for r in rs: print('%-28s %7.3f %8.2f %9.3f %9.3f %7.3f'%r)
    a=np.array([r[1:] for r in rs]);print('%-28s %7.3f %8.2f %9.3f %9.3f %7.3f'%('MEDIAN',*np.nanmedian(a,0)))
