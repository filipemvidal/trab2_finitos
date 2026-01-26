import numpy as np

def feeldof(nd, nnel, ndof):
    """
    Purpose:
        Compute system dofs associated with each element 
    
    Variable Description:
        index - system dof vector associated with element "iel"
        nd - node numbers for the element
        nnel - number of nodes per element
        ndof - number of dofs per node 
    """
    
    edof = nnel * ndof
    index = np.zeros(edof, dtype=int)
    k = 0
    
    for i in range(nnel):
        start = nd[i] * ndof
        for j in range(ndof):
            index[k] = start + j
            k += 1
    
    return index
