import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import semicircular
from scipy.interpolate import BarycentricInterpolator


# W computes W_{n+1}(x) = product(x - node)
def W(x, nodes):
    W_vals = 1

    for node in nodes:
        W_vals *= (x - node)

    return W_vals


# Functions generating the three types of nodes

def nodes_equi(a, b, n):
    return np.linspace(a, b, n + 1)


def nodes_cheb(n):
    j = np.arange(n + 1)
    return np.cos((2 * j + 1) * np.pi / (2 * (n + 1)))


def nodes_quantile(n):
    esp = np.linspace(0, 1, n + 1)
    return semicircular.ppf(esp)


# Plots W on the interval [-1,1] for a given set of nodes
def plot_W(grid, nodes, n, name):
    y = W(grid, nodes)

    plt.figure()
    plt.plot(grid, y)
    plt.xlabel("x")
    plt.ylabel(f"$W_{{{n+1}}}(x)$")
    plt.title(f"{name} nodes, n = {n}")
    plt.xlim(-1, 1)
    plt.grid(True)
    plt.show()


# 1. Equidistant nodes

def plot_W_equi(grid, n):
    nodes = nodes_equi(-1, 1, n)
    plot_W(grid, nodes, n, "Equidistant")


# 2. Chebyshev nodes

def plot_W_cheb(grid, n):
    nodes = nodes_cheb(n)
    plot_W(grid, nodes, n, "Chebyshev")


# 3. Quantile nodes

def plot_W_quantile(grid, n):
    nodes = nodes_quantile(n)
    plot_W(grid, nodes, n, "Semi-circular quantile")


# 4. Infinity norm

def norm_inf(grid, nodes):
    y = W(grid, nodes)
    return np.max(np.abs(y))


# Evaluation grid
G = np.linspace(-1, 1, 20001)
degrees = [5, 11, 15, 19]


# Parts 1, 2 and 3: plot W for different values of n

for n in degrees:
    plot_W_equi(G, n)
    plot_W_cheb(G, n)
    plot_W_quantile(G, n)



""" --------- Part 4 : compare the infinity norms --------- """

norms_equi = []
norms_cheb = []
norms_quantile = []

for n in degrees:
    equi = nodes_equi(-1, 1, n)
    cheb = nodes_cheb(n)
    quantile = nodes_quantile(n)

    norms_equi.append(norm_inf(G, equi))
    norms_cheb.append(norm_inf(G, cheb))
    norms_quantile.append(norm_inf(G, quantile))

    print(f"\nn = {n}")
    print("Equidistant:", norms_equi[-1])
    print("Chebyshev:", norms_cheb[-1])
    print("Quantile:", norms_quantile[-1])


plt.semilogy(degrees, norms_equi, "o-", label="Equidistant")
plt.semilogy(degrees, norms_cheb, "o-", label="Chebyshev")
plt.semilogy(degrees, norms_quantile, "o-", label="Quantile")

plt.xlabel("n")
plt.ylabel("infinity norm (approximate, logarithmic axis)")
plt.title("Comparison of the different infinity norms")
plt.grid(True)
plt.legend()
plt.show()


"""" --------- Part 5: interpolation of f(x) = e^(-10x^2) ------- """


def f(x):
    return np.exp(-10 * x**2)


def interpolation_error(grid, nodes):
    # Interpolate f using its values at the given nodes
    p = BarycentricInterpolator(nodes, f(nodes))

    # Evaluate the interpolation polynomial on the grid
    y = p(grid)

    # Return the maximum absolute interpolation error
    return np.max(np.abs(f(grid) - y))


errors_equi = []
errors_cheb = []
errors_quantile = []

for n in degrees:
    equi = nodes_equi(-1, 1, n)
    cheb = nodes_cheb(n)
    quantile = nodes_quantile(n)

    errors_equi.append(interpolation_error(G, equi))
    errors_cheb.append(interpolation_error(G, cheb))
    errors_quantile.append(interpolation_error(G, quantile))


plt.figure()

plt.semilogy(degrees, errors_equi, "o-", label="Equidistant")
plt.semilogy(degrees, errors_cheb, "o-", label="Chebyshev")
plt.semilogy(degrees, errors_quantile, "o-", label="Quantile")

plt.xlabel("n")
plt.ylabel("Interpolation error (approximate)")
plt.title("Interpolation of f(x) = exp(-10x²)")
plt.grid(True)
plt.legend()
plt.show()