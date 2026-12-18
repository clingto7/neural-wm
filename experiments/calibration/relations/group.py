"""Hard slot assignment vs. local motion agreement. No image or label lookups."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from neighborhood import graph

MODES = ('slots2','slots4','geometry','links')


def slots(v, capacity):
    # Stationary atom stays at zero. Farthest-first, followed by Lloyd updates.
    centers = [np.zeros(3)]
    d = np.linalg.norm(v,axis=1)
    for _ in range(capacity):
        if d.max()<1e-8:
            break
        centers.append(v[d.argmax()])
        d = np.minimum(d,np.linalg.norm(v-centers[-1],axis=1))
    ids = np.zeros(len(v),int)
    for _ in range(32):
        costs = np.stack([np.sum((v-c)**2,axis=1) for c in centers])
        new = costs.argmin(0)
        if np.array_equal(new,ids):
            break
        ids = new
        for k in range(1,len(centers)):
            if np.any(ids==k):
                centers[k] = v[ids==k].mean(0)
    return ids


def components(v,edges,tau,relative=False):
    # Conditional minimizer a = tau^2/(tau^2 + ||dv||^2) for
    # a^2 ||dv||^2 + tau^2 (1-a)^2. Contract reciprocal best edges at a>1/2.
    # Recompute evidence after each contraction to limit single-link chaining.
    u,w = edges
    # Precontract neighboring nearly stationary points to avoid serial ties
    # on large areas with exactly zero gradient. These groups may merge later.
    quiet = np.linalg.norm(v,axis=1)<.05
    link = quiet[u]&quiet[w]
    low = csr_matrix((np.ones(link.sum()),(u[link],w[link])),shape=(len(v),len(v)))
    ids = connected_components(low,directed=False)[1]
    u,w = ids[u[~link]],ids[w[~link]]
    while len(u):
        count = np.bincount(ids)
        means = np.stack([np.bincount(ids,a) for a in v.T],axis=1)/count[:,None]
        delta = np.sum((means[u]-means[w])**2,axis=1)
        width = tau
        if relative:
            speed = np.maximum(.12,np.linalg.norm(means,axis=1))
            width = tau*np.maximum(speed[u],speed[w])
        strength = width**2/(width**2+delta)
        best = np.zeros(len(count))
        np.maximum.at(best,u,strength)
        np.maximum.at(best,w,strength)
        take = (strength>.5)&(strength==best[u])&(strength==best[w])
        if not take.any():
            break
        # Resolve ties deterministically so an equal-strength chain is not
        # contracted in a single step.
        idx = np.flatnonzero(take)
        first = np.full(len(count),len(u))
        np.minimum.at(first,u[idx],idx)
        np.minimum.at(first,w[idx],idx)
        winners = idx[(idx==first[u[idx]])&(idx==first[w[idx]])]
        parent = np.arange(len(count))
        parent[w[winners]] = u[winners]
        _,remap = np.unique(parent,return_inverse=True)
        ids = remap[ids]
        u,w = remap[u],remap[w]
        keep = u!=w
        u,w = u[keep],w[keep]
    return ids


def assign(x,v,mode,tau=.35):
    if mode.startswith('slots'):
        raw = slots(v,int(mode[5:]))
    else:
        g = graph(x)
        g.eliminate_zeros()
        if mode=='geometry':
            raw = connected_components(g,directed=False)[1]
        elif mode in ('links','relative'):
            a,b = (g+g.T).nonzero()
            raw = components(v,(a[a<b],b[a<b]),tau,relative=mode=='relative')
        else:
            raise ValueError(mode)
    ids = np.zeros(len(v),dtype=np.int32)
    k = 0
    for i in np.unique(raw):
        if i==0 and mode.startswith('slots'):
            continue
        members = raw==i
        if members.sum()>=12 and np.linalg.norm(v[members].mean(0))>.12:
            k+=1
            ids[members] = k
    return ids
