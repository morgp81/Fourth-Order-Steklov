import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from problem_setup import (
    basis,
    build_matrix,
    matching_matrix,
    solve_auxiliary,
    evaluate,
    endpoint_force,
    stiffness_matrix
)

# initial problem parameters
a = 0.5
tau = 1

x = np.linspace(0, 1, 200)

#endpoint vectors
q1 = np.array([1, 0])
q2 = np.array([0, 1])

c1 = solve_auxiliary(q1, a, tau)
c2 = solve_auxiliary(q2, a, tau)

u1 = evaluate(x, c1, a, tau)
u2 = evaluate(x, c2, a, tau)

""" plt.figure(figsize=(10, 6))
plt.plot(x, u1, label='Auxiliary Solution 1 (q=[1, 0])', color='blue')
plt.plot(x, u2, label='Auxiliary Solution 2 (q=[0, 1])', color='orange')
plt.title('Auxiliary Solutions for Different Endpoint Vectors')
plt.xlabel('x')
plt.ylabel('Evaluated Solution')
plt.legend()
plt.show()

u1_0 = evaluate(0, c1, a, tau)
u2_0 = evaluate(0, c2, a, tau)
u1_1 = evaluate(1, c1, a, tau)
u2_1 = evaluate(1, c2, a, tau)
u1_a = evaluate(a, c1, a, tau)
u2_a = evaluate(a, c2, a, tau)
u1_double_prime_0 = evaluate(0, c1, a, tau, order=2)
u2_double_prime_0 = evaluate(0, c2, a, tau, order=2)
u1_double_prime_1 = evaluate(1, c1, a, tau, order=2)
u2_double_prime_1 = evaluate(1, c2, a, tau, order=2)

print("Auxiliary Solution 1 (q=[1, 0]):")
print(f"u(0) = {u1_0}, u''(0) = {u1_double_prime_0}")
print(f"u(1) = {u1_1}, u''(1) = {u1_double_prime_1}")
print(f"u(a) = {u1_a}")
print("\nAuxiliary Solution 2 (q=[0, 1]):")
print(f"u(0) = {u2_0}, u''(0) = {u2_double_prime_0}")
print(f"u(1) = {u2_1}, u''(1) = {u2_double_prime_1}")
print(f"u(a) = {u2_a}") """

K = stiffness_matrix(a, tau)
print("Stiffness Matrix K:")
print(K)

f1 = endpoint_force(c1, tau)
f2 = endpoint_force(c2, tau)
print("Endpoint Forces f:")
print(f1)
print(f2)

'Calculating the eigenvalues and eigenvectors of the stiffness matrix K...'
Eigenvalues, Eigenvectors= np.linalg.eig(K)
print(f"Eigenvector 1: {Eigenvectors[:, 0]}")
print(f"Eigenvector 2: {Eigenvectors[:, 1]}")
print(f"Eigenvalue 1: {Eigenvalues[0]}")
print(f"Eigenvalue 2: {Eigenvalues[1]}")

print(K @ Eigenvectors[:, 0] - Eigenvalues[0] * Eigenvectors[:, 0])


c = solve_auxiliary(Eigenvectors[:, 0], a, tau)
eigenvector1 = evaluate(x, c, a, tau)
c = solve_auxiliary(Eigenvectors[:, 1], a, tau)
eigenvector2 = evaluate(x, c, a, tau)

plt.figure(figsize=(10, 6))
plt.plot(x, eigenvector1, label='Eigenfunction 1', color='blue')
plt.plot(x, eigenvector2, label='Eigenfunction 2', color='red')
plt.title('Eigenfunctions of the Stiffness Matrix')
plt.xlabel('x')
plt.ylabel('Eigenfunction Value')
plt.legend()
plt.show()

""" print(np.linalg.det(matching_matrix(1, a, tau)))
print(np.linalg.det(matching_matrix(2, a, tau)))
print(np.linalg.det(matching_matrix(3, a, tau)))
 """
def matching_matrix_determinant(sigma, a, tau):
    """
    compute the determinant of the matching matrix for a given sigma.

    parameters:
        sigma (float): trial steklov eigenvalue.
        a (float): location of the interior support.
        tau (float): tension parameter.
    """
    return np.linalg.det(matching_matrix(sigma, a, tau))
def find_roots(f, x, args=()):
    """
    find roots by detecting sign changes and applying brent's method.

    parameters:
        f (function): function whose roots are being found.
        x (ndarray): discretized search interval.
        args (tuple): additional arguments passed to f.

    returns:
        ndarray: roots found within the search interval.
    """
    roots = []

    values = np.array([f(t, *args) for t in x])
    for i in range(len(x) - 1):
        if values[i] == 0:
            roots.append(x[i])

        elif values[i] * values[i+1] < 0:
            root = brentq(f, x[i], x[i+1], args=args)
            roots.append(root)

    if values[-1] == 0:
        roots.append(x[-1])

    return np.array(roots)


sigma_values = np.linspace(0, 40, 1000)

roots = find_roots(matching_matrix_determinant, sigma_values, args=(a, tau))

print("roots of the determinant of the matching matrix:")
print(roots)

determinants = [matching_matrix_determinant(sigma, a, tau) for sigma in sigma_values]

plt.figure(figsize=(10, 6))
plt.plot(sigma_values, determinants, label='Determinant of Matching Matrix', color='green')
plt.axhline(0, color='black', lw=0.5, ls='--')
for root in roots:
    plt.axvline(root, color='red', lw=0.5, ls='--', label=f'Root at σ={root:.4f}')
plt.legend()
plt.show()
