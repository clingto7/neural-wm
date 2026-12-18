"""Shared 6B proximity kernel, independent of the renderer."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


def graph(x):
    d,j = cKDTree(x).query(x,k=13)
    # Spatial regularizer only. No component extraction or motion votes.
    w = np.exp(-.5*(d/.06)**2)*(d<.105)
    w /= w.sum(1,keepdims=True)
    return csr_matrix((w.ravel(),j.ravel(),np.arange(0,w.size+1,13)),shape=(len(x),len(x)))
