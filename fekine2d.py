import numpy as np

def fekine2d(nnel, dhdx, dhdy):
    """
    Purpose:
        Determine the kinematic equation between strains and displacements
        for two-dimensional solids
    
    Variable Description:
        nnel - number of nodes per element
        dhdx - derivatives of shape functions with respect to x   
        dhdy - derivatives of shape functions with respect to y
    """
    
    kinmtx2 = np.zeros((3, nnel * 2))
    
    for i in range(nnel):
        i1 = i * 2
        i2 = i1 + 1
        kinmtx2[0, i1] = dhdx[i]
        kinmtx2[1, i2] = dhdy[i]
        kinmtx2[2, i1] = dhdy[i]
        kinmtx2[2, i2] = dhdx[i]
    
    return kinmtx2
