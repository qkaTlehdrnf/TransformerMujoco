# CEM search over (posture q0, per-joint sine amplitude A, phase phi, frequency f)
# for the fastest open-loop motion on flat ground. Usage: cem_gait.py <start: flat|stand|ring|spoke> [iters]
import mujoco, numpy as np, sys, json, time
import os
M=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "custom_env", "assets", "scene_real.xml" if os.environ.get("MODEL")=="real" else "scene_morph.xml")
m=mujoco.MjModel.from_xml_path(M); d=mujoco.MjData(m)
start=sys.argv[1]; iters=int(sys.argv[2]) if len(sys.argv)>2 else 30
key=np.load(os.path.join(os.path.dirname(M), "spoke_pose_r30.npy")) if start=="spoke" else m.key_qpos[m.key(start).id].copy()
lo,hi=m.jnt_range[1:].T; act=m.actuator_trnid[:,0]-1  # motor i drives joint act[i] (0-based among the 20)
KP,KD=12.0,0.4; TMAX=float(os.environ.get('STALL',5)); WMAX=float(os.environ.get('WMAX',0))  # WMAX>0: DC torque-speed curve
DT=m.opt.timestep; SUB=int(round(0.02/DT))
SECS=float(__import__("os").environ.get("SECS",5))
def unpack(th):
    q0=np.clip(th[:20],lo,hi); A=np.clip(th[20:40],0,1.2); ph=th[40:60]; f=float(np.clip(th[60],0.3,3.0)); return q0,A,ph,f
def rollout(th, secs=5.0, frames=None):
    q0,A,ph,f=unpack(th)
    d.qpos[:]=key; d.qpos[7:]=q0; d.qvel[:]=0; mujoco.mj_forward(m,d)
    # lift so nothing starts below the floor
    zmin=min(d.geom_xpos[g][2]-m.geom_rbound[g] for g in range(m.ngeom) if 1<=m.geom_bodyid[g]<=21)
    d.qpos[2]+=0.01-zmin if zmin<0.01 else 0
    energy=0.0; t=0.0; p0=None
    n=int((0.6+secs)/0.02)
    for k in range(n):
        t=k*0.02
        if t<0.6: tgt=q0                       # settle
        else:
            if p0 is None: p0=d.subtree_com[1][:2].copy()
            tgt=np.clip(q0+A*np.sin(2*np.pi*f*(t-0.6)+ph),lo,hi)
        for _ in range(SUB):
            tau=KP*(tgt-d.qpos[7:])-KD*d.qvel[6:]
            if WMAX>0:
                w=d.qvel[6:]/WMAX; tau=np.clip(tau,TMAX*np.clip(-1-w,-1,0),TMAX*np.clip(1-w,0,1))
            else: tau=np.clip(tau,-TMAX,TMAX)
            d.ctrl[:]=tau[act]; mujoco.mj_step(m,d)
            if p0 is not None: energy+=np.abs(tau*d.qvel[6:]).sum()*DT
        if frames is not None and k%2==0: frames(d)
    disp=d.subtree_com[1][:2]-p0
    return float(np.linalg.norm(disp))/secs, energy/secs, disp
if __name__=="__main__":
    rng=np.random.default_rng(hash(start)%1000)
    init=sys.argv[3] if len(sys.argv)>3 else None
    if init:   # refine a found gait
        mu=np.load(init); sd=np.concatenate([np.full(20,0.1),np.full(20,0.08),np.full(20,0.4),[0.2]])
    else:
        mu=np.concatenate([key[7:],np.full(20,0.3),np.zeros(20),[1.5]])
        sd=np.concatenate([np.full(20,0.3),np.full(20,0.25),np.full(20,1.5),[0.6]])
    best=(-1,None,0); t0=time.time()
    for it in range(iters):
        X=mu+sd*rng.standard_normal((40,61))
        R=[rollout(x, secs=SECS) for x in X]; F=np.array([r[0] for r in R])
        i=F.argmax()
        if F[i]>best[0]: best=(F[i],X[i].copy(),R[i][1])
        el=X[np.argsort(F)[-8:]]; mu=el.mean(0); sd=0.8*sd+0.2*(el.std(0)+np.r_[np.full(20,0.02),np.full(20,0.02),np.full(20,0.1),[0.05]])
        print(f"{start} it {it} best-of-iter {F.max():.2f} m/s  mean-elite {np.sort(F)[-8:].mean():.2f}  overall {best[0]:.2f} m/s @ {best[2]:.0f} W  ({time.time()-t0:.0f}s)",flush=True)
        np.save(f"best_{start}{__import__('os').environ.get('TAG','')}.npy",best[1])
    v,p,disp=rollout(best[1]); print("FINAL",start,"speed",round(v,3),"m/s power",round(p,1),"W disp",np.round(disp,2))
