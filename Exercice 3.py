import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return abs(x)

# (a) construct the minimax polynomial for a given set of nodes, for instance Chebyshev nodes;


# unsorted_x_nodes \subset [0,1]
def minimax(unsorted_x_nodes):
    x_nodes = np.sort(unsorted_x_nodes) # ordering nodes
    m = len(x_nodes) - 2
    matrix = np.zeros((m+2, m+2)) # creating the matrix
    b = np.zeros(m+2)
    for k in range(0, m+2):
        b[k] = abs(x_nodes[k])
        for j in range(0, m + 2):
            if j == m + 1:
                matrix[k][j] = (-1)**k
            else:
                matrix[k][j] = x_nodes[k]**(2*j)

    u = np.linalg.solve(matrix, b)
    l = len(u) - 1
    E = u[l]
    coeffs = np.zeros(l)
    for i in range(0, l):
        coeffs[i] = u[i]

    return coeffs, E


# (b) Find the point x_max where the error between f and the minimax polynomial is largest

# p(x**2)
def p(x, coeffs):
    m = len(coeffs)
    ev = 0
    for i in range(0, m):
        ev += coeffs[i] * x**(2*i)
    return ev


def find_max_error(coeffs):
    grid = np.linspace(0, 1, 100001)
    signed_errors = np.abs(grid) - p(grid, coeffs)
    index = np.argmax(np.abs(signed_errors))

    return signed_errors[index], grid[index]


# (c)

# Method that exchanges a node while preserving alternation
def update_nodes(x_nodes, x_star, err_star, E):
    new_nodes = x_nodes.copy()
    index = np.searchsorted(x_nodes, x_star)

    # Case 1: x_star is on the left of the first node or is the first node
    if index == 0:
        # - Same sign => replace x_nodes[0] with x_star
        # - Opposite sign => replace last node with x_star and sort new_nodes
        is_same_sign = (np.sign(err_star) == np.sign(E))
        if is_same_sign:
            new_nodes[0] = x_star
        else:
            new_nodes[-1] = x_star
            new_nodes = np.sort(new_nodes)


    # Case 2: x_star is to the right of the last node
    elif index == len(x_nodes):
        # - Same sign: replace the last node with x_star
        # - Opposite sign: replace first node with x_star and sort new_nodes
        is_same_sign = (np.sign(err_star) == np.sign(((-1)**(len(x_nodes) - 1)) * E))
        if is_same_sign:
            new_nodes[-1] = x_star
        else:
            new_nodes[0] = x_star
            new_nodes = np.sort(new_nodes)

    # Case 3: x_star lies between x_nodes[index - 1] and x_nodes[index]
    else:
        # - Same sign => replace x_nodes[index - 1] with x_star
        # - Opposite sign => replace x_nodes[index] with x_star
        is_same_sign = (np.sign(err_star) == np.sign(((-1) ** (index - 1)) * E))
        if is_same_sign:
            new_nodes[index - 1] = x_star
        else:
            new_nodes[index] = x_star

    return new_nodes


def step_2c(x_nodes, x_star, err_star, E):
    new_nodes = update_nodes(x_nodes, x_star, err_star, E)
    new_coeffs, new_E = minimax(new_nodes)
    return new_nodes, new_coeffs, new_E


# (d))


def remez(m, tol=1e-8, max_iter=50):
    # 1. Initialize m + 2 Chebyshev nodes in (0, 1)
    k = np.arange(m + 2)
    x_nodes = np.sort(np.cos((2*k + 1) * np.pi / (4*(m + 2))))

    # 2. Compute initial minimax polynomial and error E on x_nodes (step 2a)
    coeffs, E = minimax(x_nodes)

    # 3. Iterate until the error stabilizes (step 2d)
    for iteration in range(max_iter):
        err_star, x_star = find_max_error(coeffs)

        if abs(err_star) - abs(E) < tol:
            break

        x_nodes, coeffs, E = step_2c(x_nodes, x_star, err_star, E)

    else:
        raise RuntimeError("Maximum number of iterations reached")

    return x_nodes, coeffs, abs(E)


# last step


m = 4
nodes_pos, coeffs_8, error_8 = remez(m)

print("Coefficients:", coeffs_8)
print("Alternating nodes:", nodes_pos)
print("Minimax error:", error_8)

# Compute the error function on the simpler grid x (for visualisation only)
x = np.linspace(0, 1, 1001)
errors = f(x) - p(x, coeffs_8)

# Plot the error function and alternating nodes
plt.plot(x, errors, label="Error")
plt.scatter(nodes_pos, f(nodes_pos) - p(nodes_pos, coeffs_8),
            label="Alternating nodes")

# Display the two error levels
plt.axhline(error_8)
plt.axhline(-error_8)

plt.xlabel("x")
plt.ylabel("Error")
plt.title("Equioscillation of the error (degree 8)")
plt.legend()
plt.show()