"""Figure for av_topology.py: vessel branches coloured by label (red artery, blue vein, grey unlabelled), flow arrows,
junction types. Usage: python -I scripts/plot_av_topology.py results/av_topology"""
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=np.load(sys.argv[1]+'/graph.npz'); xyz=G['xyz']; ptr=G['path_ptr']; pn=G['path_nodes']; lab=G['branch_label']; sg=G['branch_sign']
fig,axs=plt.subplots(1,2,figsize=(20,8))
for ax,(i,j,nm) in zip(axs,[(0,2,'x-z (sum over elevation)'),(0,1,'x-elevation (sum over depth)')]):
    for b in range(len(ptr)-1):
        p=xyz[pn[ptr[b]:ptr[b+1]]]; c={1:'red',-1:'dodgerblue',0:'0.6'}[int(lab[b])]
        ax.plot(p[:,i],p[:,j],c=c,lw=2 if lab[b] else 0.6)
        if sg[b]!=0 and len(p)>=4:
            m=len(p)//2; d=(p[m+1]-p[m-1])*sg[b]; ax.annotate('',xy=(p[m,i]+d[i]*3,p[m,j]+d[j]*3),xytext=(p[m,i],p[m,j]),arrowprops=dict(arrowstyle='->',color='k',lw=0.8))
    jn=G['junction_nodes']; jt=G['junction_type']
    for t,c,mk in (('diverging','red','^'),('converging','blue','v'),('mixed','green','s')):
        k=jn[jt==t]; ax.scatter(xyz[k,i],xyz[k,j],c=c,marker=mk,s=60,edgecolor='k',zorder=5,label=t)
    ax.set_title(nm); ax.set_aspect('equal');
    if j==2: ax.invert_yaxis()
axs[0].legend()
plt.tight_layout(); plt.savefig(sys.argv[1]+'/graph.png',dpi=70)
