import numpy as np

def fematiso(iopt, elastic, poisson):
    """
    Purpose:
        Determine the constitutive equation for isotropic material
    
    Variable Description:
        elastic - elastic modulus
        poisson - Poisson's ratio   
        iopt=1 - plane stress analysis
        iopt=2 - plane strain analysis
        iopt=3 - axisymmetric analysis
        iopt=4 - three dimensional analysis
    """
    
    if iopt == 1:  # plane stress
        matmtrx = elastic / (1 - poisson * poisson) * np.array([
            [1, poisson, 0],
            [poisson, 1, 0],
            [0, 0, (1 - poisson) / 2]
        ])
    
    elif iopt == 2:  # plane strain
        matmtrx = elastic / ((1 + poisson) * (1 - 2 * poisson)) * np.array([
            [(1 - poisson), poisson, 0],
            [poisson, (1 - poisson), 0],
            [0, 0, (1 - 2 * poisson) / 2]
        ])
    
    elif iopt == 3:  # axisymmetry
        matmtrx = elastic / ((1 + poisson) * (1 - 2 * poisson)) * np.array([
            [(1 - poisson), poisson, poisson, 0],
            [poisson, (1 - poisson), poisson, 0],
            [poisson, poisson, (1 - poisson), 0],
            [0, 0, 0, (1 - 2 * poisson) / 2]
        ])
    
    else:  # three-dimension
        matmtrx = elastic / ((1 + poisson) * (1 - 2 * poisson)) * np.array([
            [(1 - poisson), poisson, poisson, 0, 0, 0],
            [poisson, (1 - poisson), poisson, 0, 0, 0],
            [poisson, poisson, (1 - poisson), 0, 0, 0],
            [0, 0, 0, (1 - 2 * poisson) / 2, 0, 0],
            [0, 0, 0, 0, (1 - 2 * poisson) / 2, 0],
            [0, 0, 0, 0, 0, (1 - 2 * poisson) / 2]
        ])
    
    return matmtrx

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

def feasmbl1(kk, k, index):
    """
    Purpose:
        Assembly of element matrices into the system matrix
    
    Variable Description:
        kk - system matrix
        k  - element matrix
        index - d.o.f. vector associated with an element
    """
    
    edof = len(index)
    for i in range(edof):
        ii = index[i]
        for j in range(edof):
            jj = index[j]
            kk[ii, jj] = kk[ii, jj] + k[i, j]
    
    return kk

def feaplyc2(kk, ff, bcdof, bcval):
    """
    Purpose:
        Apply constraints to matrix equation [kk]{x}={ff}
    
    Variable Description:
        kk - system matrix before applying constraints 
        ff - system vector before applying constraints
        bcdof - a vector containing constrained d.o.f
        bcval - a vector containing constrained values
        
        For example, there are constraints at d.o.f=2 and 10
        and their constrained values are 0.0 and 2.5, 
        respectively. Then, bcdof[0]=2 and bcdof[1]=10; and
        bcval[0]=1.0 and bcval[1]=2.5.
    """
    
    n = len(bcdof)
    sdof = kk.shape[0]
    
    for i in range(n):
        c = bcdof[i]
        for j in range(sdof):
            kk[c, j] = 0
        
        kk[c, c] = 1
        ff[c] = bcval[i]
    
    return kk, ff