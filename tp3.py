import numpy as np
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.spatial.distance import cdist
np.set_printoptions(precision=4, suppress=True)
enc = {'non':0.0,'parfois':0.3,'souvent':0.7,'tres':1.0}
rows = [('tres','non','non','parfois'),('parfois','parfois','souvent','non'),('non','tres','non','parfois'),
        ('souvent','parfois','non','parfois'),('non','tres','non','parfois'),('non','non','tres','parfois')]
X = np.array([[enc[v] for v in r] for r in rows])
print("X=\n",X)
G = np.array([[.3,.1,.2,.6],[.2,.2,.6,.5]])

def kmeans(X,G,metric='euclidean',verbose=False,maxit=100):
    G=G.copy(); lab=None; it=0
    while it<maxit:
        it+=1
        D=cdist(X,G,metric); new=D.argmin(1)
        if verbose: print(f"iter {it}\nD=\n{D}\nlabels={new+1}")
        if lab is not None and (new==lab).all(): break
        lab=new
        Gn=np.array([X[lab==k].mean(0) if (lab==k).any() else G[k] for k in range(len(G))])
        if verbose: print("centroids\n",Gn)
        if np.allclose(Gn,G): G=Gn; break
        G=Gn
    return lab,G,it
print("=== Ex1/2.1 ===")
lab,Gf,it=kmeans(X,G,verbose=True)
km=KMeans(2,init=G,n_init=1).fit(X)
print("sklearn",km.labels_+1,km.cluster_centers_,km.inertia_,km.n_iter_)
print("=== Ex2.5 ===")
for m in ['euclidean','cityblock','chebyshev','cosine']:
    # cosine on a zero vector would be nan; none here
    lab,Gm,it=kmeans(X,G,m)
    W=sum(((X[lab==k]-Gm[k])**2).sum() for k in range(2))
    mu=X.mean(0); B=sum((lab==k).sum()*((Gm[k]-mu)**2).sum() for k in range(2))
    sil=silhouette_score(X,lab,metric=m) if len(set(lab))>1 else float('nan')
    db=davies_bouldin_score(X,lab); ch=calinski_harabasz_score(X,lab)
    print(m,lab+1,it,"W=%.4f B=%.4f T=%.4f sil=%.4f DB=%.4f CH=%.4f"%(W,B,W+B,sil,db,ch))
for k in (2,3):
    km=KMeans(k,n_init=10,random_state=0).fit(X); print("k",k,km.inertia_,silhouette_score(X,km.labels_))
print("=== Ex3 ===")
mu=X.mean(0); s2=X.var(0); s2u=X.var(0,ddof=1)
print("mu",mu,"sigma2",s2,"sigma",np.sqrt(s2),"sigma2 unbiased",s2u)
def p(x,mu=mu,s2=s2): return np.prod(np.exp(-(x-mu)**2/(2*s2))/np.sqrt(2*np.pi*s2),axis=-1)
px=p(X); print("p(x)",px)
print("partial pdf\n",norm.pdf(X,mu,np.sqrt(s2)))
print("z\n",(X-mu)/np.sqrt(s2))
print("mean p",px.mean(),"min",px.min())
Xc=X-mu; C=Xc.T@Xc/len(X); print("cov (1/n)\n",C,"\ncov (1/(n-1))\n",np.cov(X.T)); 
print("corr\n",np.corrcoef(X.T))
N=np.array([[.85,.15,0,0],[1,0,0,0],[0,.15,.8,.6],[.4,.15,.4,.4]])
print("p new",p(N)); print("z new\n",(N-mu)/np.sqrt(s2))
Dn=cdist(N,Gf); print("dist new to final centroids\n",Dn)
lab=KMeans(2,init=G,n_init=1).fit(X).labels_
rad=[cdist(X[lab==k],Gf[k:k+1]).max() for k in range(2)]; print("radius",rad)
# Mahalanobis? skip
