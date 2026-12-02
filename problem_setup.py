
"""section 2: fourth-order steklov problem on the interval."""

import numpy as np
from scipy.optimize import brentq


def basis(x, tau, order=0):
    """
    evaluate the basis functions from equation (8) or their
    derivatives.

    parameters:
        x (float): position along the interval.
        tau (float): tension parameter.
        order (int): derivative order (0, 1, 2, or 3).

    returns:
        ndarray: four evaluated basis functions.
    """
    k = np.sqrt(tau)
    C = np.cosh(k*x)
    S = np.sinh(k*x)

    return np.array([ # basis functions and their derivatives
        [1, x, C, S],
        [0, 1, k*S, k*C],
        [0, 0, k**2*C, k**2*S],
        [0, 0, k**3*S, k**3*C]
    ])[order]


def build_matrix(a, tau):
    """
    construct the 8x8 coefficient matrix using the boundary
    and matching conditions in equations (9) and (10).

    parameters:
        a (float): location of the interior support.
        tau (float): tension parameter.

    returns:
        ndarray: 8x8 coefficient matrix.
    """
    if not 0 < a < 1 or tau <= 0:
        raise ValueError('require 0 < a < 1 and tau > 0')

    A = np.zeros((8, 8)) # eight equations and eight unknowns

    # endpoint displacements: u(0) = q0 and u(1) = q1
    A[0, :4] = basis(0, tau)
    A[1, 4:] = basis(1, tau)

    # zero endpoint bending moments
    A[2, :4] = basis(0, tau, 2)
    A[3, 4:] = basis(1, tau, 2)

    # zero displacement at the support
    A[4, :4] = basis(a, tau)
    A[5, 4:] = basis(a, tau)

    # match slope and curvature at the support
    for row, order in [(6, 1), (7, 2)]:
        A[row, :4] = basis(a, tau, order)
        A[row, 4:] = -basis(a, tau, order) # left - right = 0

    return A


def solve_auxiliary(q, a, tau):
    """
    solve the auxiliary linear system from equations (9)
    and (10) for the eight unknown coefficients.

    parameters:
        q (array-like): prescribed endpoint displacements.
        a (float): location of the interior support.
        tau (float): tension parameter.

    returns:
        ndarray: eight solution coefficients.
    """
    b = np.zeros(8) # right-hand side of the linear system
    b[:2] = q # prescribe endpoint displacements

    # solve for the eight unknown coefficients
    return np.linalg.solve(build_matrix(a, tau), b)


def evaluate(x, c, a, tau, order=0):
    """
    evaluate the piecewise solution from equation (8) or
    one of its derivatives.

    parameters:
        x (float or array-like): evaluation positions.
        c (ndarray): eight solution coefficients.
        a (float): location of the interior support.
        tau (float): tension parameter.
        order (int): derivative order (0, 1, 2, or 3).

    returns:
        ndarray: evaluated solution or derivative values.
    """
    x = np.atleast_1d(x)
    values = []

    for t in x:

        # select coefficients based on the subinterval
        if t <= a:
            coefficients = c[:4]
        else:
            coefficients = c[4:]

        # evaluate the linear combination of basis functions
        value = basis(t, tau, order) @ coefficients

        values.append(value)

    return np.array(values)


def endpoint_force(c, tau):
    """
    calculate the endpoint forces using the first and third
    derivatives as described in equation (11).

    parameters:
        c (ndarray): eight solution coefficients.
        tau (float): tension parameter.

    returns:
        ndarray: left and right endpoint forces.
    """
    # left endpoint force: u'''(0) - tau*u'(0)
    f0 = (basis(0, tau, 3) - tau*basis(0, tau, 1)) @ c[:4]

    # right endpoint force: tau*u'(1) - u'''(1)
    f1 = (tau*basis(1, tau, 1) - basis(1, tau, 3)) @ c[4:]

    return np.array([f0, f1])


def stiffness_matrix(a, tau):
    """
    construct the 2x2 stiffness matrix by solving the
    auxiliary problem for each endpoint.

    parameters:
        a (float): location of the interior support.
        tau (float): tension parameter.

    returns:
        ndarray: 2x2 stiffness matrix.
    """
    # auxiliary solution for q = [1, 0]
    c1 = solve_auxiliary([1, 0], a, tau)

    # auxiliary solution for q = [0, 1]
    c2 = solve_auxiliary([0, 1], a, tau)

    # use endpoint force vectors as the matrix columns
    return np.column_stack((
        endpoint_force(c1, tau),
        endpoint_force(c2, tau)
    ))


def stiffness_modes(a, tau):
    """
    solve the stiffness matrix eigenvalue problem and
    reconstruct the corresponding eigenfunctions.

    parameters:
        a (float): location of the interior support.
        tau (float): tension parameter.

    returns:
        values (ndarray): two steklov eigenvalues.
        modes (list): coefficients of each eigenfunction.
    """
    K = stiffness_matrix(a, tau)

    # verify that the stiffness matrix is symmetric
    if not np.allclose(K, K.T):
        raise ValueError('stiffness matrix is not symmetric')

    # solve the eigenvalue problem
    values, vectors = np.linalg.eigh(K)

    # reconstruct eigenfunctions using endpoint eigenvectors
    modes = [solve_auxiliary(q, a, tau) for q in vectors.T]

    return values, modes


def matching_matrix(sigma, a, tau):
    """
    equation (7)

    parameters:
        sigma (float): trial steklov eigenvalue.
        a (float): location of the interior support.
        tau (float): tension parameter.

    returns:
        ndarray: 8x8 eigenvalue-dependent matching matrix.
    """
    M = build_matrix(a, tau)

    # left eigenvalue boundary condition
    M[0, :4] = (basis(0, tau, 3)- tau*basis(0, tau, 1)- sigma*basis(0, tau))

    # right eigenvalue boundary condition
    M[1, 4:] = (tau*basis(1, tau, 1) - basis(1, tau, 3) - sigma*basis(1, tau))

    return M
