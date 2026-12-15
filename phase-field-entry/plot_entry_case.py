import numpy as np, json, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
TAG=sys.argv[1]; D=np.load('mh_results/%s/fields.npz'%TAG)
K=D['K']; T=D['T']; n=len(K); pg0=0.0833333
fig,axs=plt.subplots(3,n,figsize=(1.95*n,8.2))
for j,k in enumerate(K):
    F=D['phi_%d'%k]; Rg=D['rg_%d'%k]; Pg=D['pg_%d'%k]
    fg=np.clip((1-F)*0.5,0,1); gas=fg>0.5
    axs[0,j].imshow(F,origin='lower',cmap='RdBu_r',vmin=-1,vmax=1); axs[0,j].set_title('t=%.0f'%T[j],fontsize=9)
    Rm=np.where(gas,Rg,np.nan); Pm=np.where(gas,Pg*1e3,np.nan)
    vmax=float(np.nanmax(Rm)) if np.isfinite(Rm).any() else 0.6
    pmax=float(np.nanmax(Pm)) if np.isfinite(Pm).any() else 90
    im1=axs[1,j].imshow(Rm,origin='lower',cmap='viridis',vmin=0.45,vmax=max(0.58,vmax*0.98))
    im2=axs[2,j].imshow(Pm,origin='lower',cmap='magma',vmin=60,vmax=max(88,pmax*0.98))
    for i in range(3):
        axs[i,j].set_xticks([]); axs[i,j].set_yticks([]); axs[i,j].axhline(70,color='w',lw=.3,ls=':')
    for im,ax in ((im1,axs[1,j]),(im2,axs[2,j])):
        if j==n-1: plt.colorbar(im,ax=ax,fraction=0.05,pad=0.02).ax.tick_params(labelsize=6)
axs[0,0].set_ylabel('phi',fontsize=9); axs[1,0].set_ylabel('rho_g',fontsize=8); axs[2,0].set_ylabel('p_g x1e3',fontsize=8)
plt.tight_layout(); plt.savefig('mh_results/%s/cloud.png'%TAG,dpi=150); plt.close()
rec=json.load(open('mh_results/%s/events.json'%TAG)); tt=np.array([r['t'] for r in rec])
fig,axs=plt.subplots(1,3,figsize=(12.5,3.2))
axs[0].plot(tt,[r['cy'] for r in rec],'o-',ms=2); axs[0].axhline(70,ls=':',c='k'); axs[0].set_xlabel('t'); axs[0].set_ylabel('cy'); axs[0].set_title('body centre')
axs[1].plot(tt,[r['vy'] for r in rec],'o-',ms=2,c='C0'); ax1=axs[1].twinx(); ax1.plot(tt,[r['Fy'] for r in rec],'s--',ms=2,c='r')
axs[1].set_xlabel('t'); axs[1].set_ylabel('vy',color='C0'); ax1.set_ylabel('Fy',color='r'); axs[1].set_title('vy / Fy')
axs[2].plot(tt,[r['n'] for r in rec],'o-',ms=2,c='m',label='n pocket'); ax2=axs[2].twinx()
ax2.plot(tt,[r['Vg'] for r in rec],'s--',ms=2,c='g',label='Vg'); axs[2].set_xlabel('t'); axs[2].legend(loc='upper left',fontsize=7); ax2.legend(loc='upper right',fontsize=7)
axs[2].set_title('pockets / V_gas')
plt.tight_layout(); plt.savefig('mh_results/%s/curves.png'%TAG,dpi=150)
print('ok',n,list(T))
