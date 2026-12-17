"""Spatial baselines. All edges use the anonymous initial XYZ only."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def neighbors(xyz):
    # Local spatial continuity; cap links relative to local point spacing.
    d, j = cKDTree(xyz).query(xyz, k=13)
    d, j = d[:,1:], j[:,1:]
    scale = np.maximum(d[:,3], .0001)
    valid = d < 2.5*np.minimum(scale[:,None],scale[j])
    return np.where(valid,j,np.arange(len(xyz))[:,None]).astype('i4')


def diffuse(q, ids, graph, steps=80):
    # Same graph, no network. Clamp visible solutions throughout propagation.
    predicted = np.zeros(len(graph),dtype='f4')
    predicted[ids] = q
    k = graph.shape[1]
    trans = csr_matrix((np.full(graph.size,1/k,dtype='f4'),graph.ravel(),
                        np.arange(0,graph.size+1,k,dtype='i4')), shape=(len(graph),len(graph)))
    for _ in range(steps):
        predicted = trans @ predicted
        predicted[ids] = q
    return predicted


def components(values, ids, graph):
    # Sanity baseline for disconnected scenes: one vote per visible point.
    n,k = graph.shape
    adjacency = csr_matrix((np.ones(graph.size,dtype=bool),graph.ravel(),
                            np.arange(0,graph.size+1,k,dtype='i4')), shape=(n,n))
    count, group = connected_components(adjacency, directed=False)
    seen = np.bincount(group[ids],minlength=count)
    votes = np.bincount(group[ids],weights=values[ids],minlength=count)
    return (votes/np.maximum(seen,1))[group]
