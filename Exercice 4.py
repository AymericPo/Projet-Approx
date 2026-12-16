from scipy.optimize import minimize_scalar
import numpy as np
import matplotlib.pyplot as plt

# Helper method that computes B(t) for a given value of \alpha
def B(t, alpha):
    return ((1 - t) ** 3 + 3 * (1 - t) ** 2 * t + alpha * 3 * (1 - t) * t ** 2,
            alpha * 3 * (1 - t) ** 2 * t + 3 * (1 - t) * t ** 2 + t ** 3)


# Helper method that computes the euclidean norm of B(t) for a given value of \alpha
def norm_euc_B(t, alpha):
    x, y = B(t, alpha)
    return np.sqrt(x**2 + y**2)


# Computes the radial error
def r_alpha(t, alpha):
    return norm_euc_B(t, alpha) - 1


# 3. Plotting

G = np.linspace(0, 1, 20001)

alpha_list = [0.55, 0.553, 0.555, 5, 10]

for el in alpha_list:
    y = r_alpha(G, el)
    plt.plot(G, y)
    plt.xlabel("t")
    plt.ylabel("Radial error")
    plt.title(f"alpha = {el}")
    plt.grid(True)
    plt.show()



# 4. Max error

for alpha in alpha_list:
    y = r_alpha(G, alpha)

    # A. Maximum radial error
    id_max_pos = np.argmax(y)
    max_error_pos = y[id_max_pos]
    t_max_pos = G[id_max_pos]

    # B. Minimum radial error
    id_max_neg = np.argmin(y)
    max_error_neg = y[id_max_neg]
    t_max_neg = G[id_max_neg]

    print(f"For alpha = {alpha} we have the following errors :")
    print(f"Max positive error: {max_error_pos} at t = {t_max_pos}")
    print(f"Max negative error: {max_error_neg} at t = {t_max_neg}\n")


# 4.5

def R(alpha):
    return np.max(np.abs(r_alpha(G, alpha)))


result = minimize_scalar(R, bounds=(0.5, 0.6), method = "bounded")

best_alpha = result.x
R_best_alpha = result.fun

print(f"The value of alpha that minimizes the error is : {best_alpha}, whose value is R(alpha) = {R_best_alpha}")



# 4.6 


alpha_plus = 4 * (np.sqrt(2) - 1) / 3

# Plot of the target curve
theta = np.linspace(0, np.pi / 2, 20001)
plt.plot(np.cos(theta), np.sin(theta), label="Target curve")

# plot of the bezier curves
plt.plot(*B(G, alpha_plus), "--", label="Midpoint interpolation")
plt.plot(*B(G, best_alpha), ":", label="Best approximation")

# plot of the control polygons
plt.plot([1, 1, alpha_plus, 0], [0, alpha_plus, 1, 1],"o--", label="Midpoint control polygon")

plt.plot([1, 1, best_alpha, 0], [0, best_alpha, 1, 1], "o:", label="Optimal control polygon")

plt.axis("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

# 4.7


plt.plot(G, r_alpha(G, alpha_plus), label="Midpoint interpolation error curve (alpha = alpha_+)")
plt.plot(G, r_alpha(G, best_alpha), label="Best approximation error curve (alpha = alpha_opt)")
plt.xlabel("t")
plt.ylabel("Error")
plt.legend()
plt.grid(True)
plt.show()

R_plus = R(alpha_plus)
print(f"Midpoint interpolation error: {R_plus}")
print(f"Best approximation error: {R_best_alpha}")
print(f"Relative improvement: {1 - R_best_alpha / R_plus}")