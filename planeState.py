import numpy as np
from femUtils import *

def calculatePlaneState(
        nel, nnel, ndof, nnode,
        gcoord, nodes, bcdof, bcval, applied_forces, emodule, poisson
):
    """Function to calculate nodal displacements and element stresses
    
    Parameters
    ----------
    nel : int
        Number of elements
    nnel : int
        Number of nodes per element
    ndof : int
        Number of degrees of freedom per node
    nnode : int
        Total number of nodes in the system
    gcoord : ndarray
        Nodal coordinate values (array of shape (nnode, 2))
    nodes : ndarray
        Nodal connectivity for each element (array of shape (nel, nnel))
    bcdof : ndarray
        Degrees of freedom associated with boundary conditions
    bcval : ndarray
        Boundary condition values associated with the dofs in bcdof
    emodule : float
        Elastic modulus
    poisson : float
        Poisson's ratio
        
    Returns
    -------
    displace : dict
        Dictionary of displacements keyed by degree of freedom
    stress_dict : dict
        Dictionary of element stresses
    """


    sdof = nnode * ndof  # total system dofs
    edof = nnel * ndof  # degrees of freedom per element
    # initialization of matrices and vectors
    ff = np.zeros(sdof)  # system force vector
    kk = np.zeros((sdof, sdof))  # system matrix
    disp = np.zeros(sdof)  # system displacement vector
    eldisp = np.zeros(edof)  # element displacement vector
    stress = np.zeros((nel, 3))  # matrix containing stress components
    strain = np.zeros((nel, 3))  # matrix containing strain components
    index = np.zeros(edof, dtype=int)  # index vector
    kinmtx = np.zeros((3, edof))  # kinematic matrix
    matmtx = np.zeros((3, 3))  # constitutive matrix

    for dof, value in applied_forces.items():
        ff[dof] = value

    # compute element matrices and vectors, and assemble
    matmtx = fematiso(1, emodule, poisson)  # constitutive matrix

    for iel in range(nel):  # loop for the total number of elements
        nd = np.zeros(3, dtype=int)
        nd[0] = nodes[iel, 0]  # 1st connected node for (iel)-th element
        nd[1] = nodes[iel, 1]  # 2nd connected node for (iel)-th element
        nd[2] = nodes[iel, 2]  # 3rd connected node for (iel)-th element
        
        x1 = gcoord[nd[0], 0]
        y1 = gcoord[nd[0], 1]  # coord values of 1st node
        x2 = gcoord[nd[1], 0]
        y2 = gcoord[nd[1], 1]  # coord values of 2nd node
        x3 = gcoord[nd[2], 0]
        y3 = gcoord[nd[2], 1]  # coord values of 3rd node
        
        index = feeldof(nd, nnel, ndof)  # extract system dofs for the element
        
        # find the derivatives of shape functions
        area = 0.5 * (x1*y2 + x2*y3 + x3*y1 - x1*y3 - x2*y1 - x3*y2)  # area of triangle
        area2 = area * 2
        dhdx = (1/area2) * np.array([y2-y3, y3-y1, y1-y2])  # derivatives w.r.t. x
        dhdy = (1/area2) * np.array([x3-x2, x1-x3, x2-x1])  # derivatives w.r.t. y
        
        kinmtx = fekine2d(nnel, dhdx, dhdy)  # kinematic matrix
        
        k = kinmtx.T @ matmtx @ kinmtx * area  # element stiffness matrix
        
        kk = feasmbl1(kk, k, index)  # assemble element matrices

    # apply boundary conditions
    kk, ff = feaplyc2(kk, ff, bcdof, bcval)

    # solve the matrix equation
    disp = np.linalg.solve(kk, ff)

    # element stress computation (post computation)
    for ielp in range(nel):  # loop for the total number of elements
        nd = np.zeros(3, dtype=int)
        nd[0] = nodes[ielp, 0]  # 1st connected node for (iel)-th element
        nd[1] = nodes[ielp, 1]  # 2nd connected node for (iel)-th element
        nd[2] = nodes[ielp, 2]  # 3rd connected node for (iel)-th element
        
        x1 = gcoord[nd[0], 0]
        y1 = gcoord[nd[0], 1]  # coord values of 1st node
        x2 = gcoord[nd[1], 0]
        y2 = gcoord[nd[1], 1]  # coord values of 2nd node
        x3 = gcoord[nd[2], 0]
        y3 = gcoord[nd[2], 1]  # coord values of 3rd node
        
        index = feeldof(nd, nnel, ndof)  # extract system dofs for the element
        
        # extract element displacement vector
        for i in range(edof):
            eldisp[i] = disp[index[i]]
        
        area = 0.5 * (x1*y2 + x2*y3 + x3*y1 - x1*y3 - x2*y1 - x3*y2)  # area of triangle
        area2 = area * 2
        dhdx = (1/area2) * np.array([y2-y3, y3-y1, y1-y2])  # derivatives w.r.t. x
        dhdy = (1/area2) * np.array([x3-x2, x1-x3, x2-x1])  # derivatives w.r.t. y
        
        kinmtx = fekine2d(nnel, dhdx, dhdy)  # kinematic matrix
        
        estrain = kinmtx @ eldisp  # compute strains
        estress = matmtx @ estrain  # compute stresses
        
        for i in range(3):
            strain[ielp, i] = estrain[i]  # store for each element
            stress[ielp, i] = estress[i]  # store for each element

    # print fem solutions
    num = np.arange(0, sdof)
    displace = {int(num[i]): disp[i] for i in range(sdof)}
    stress_dict = {int(i): stress[i, :].tolist() for i in range(nel)}

    return displace, stress_dict