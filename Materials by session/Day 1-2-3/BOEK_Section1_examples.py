# BOEK 2026 - Section 1
# Python code for the examples in the slides, in the same order as the slides.
#
# How to use: run one block at a time (each block starts with "# %%").
# We only need two packages:
#   numpy      -> for numbers and matrices
#   matplotlib -> for graphs

# %% Load the packages
import numpy as np
import matplotlib.pyplot as plt

# Print normal numbers instead of scientific notation (like 4.78e+04)
np.set_printoptions(suppress=True)


# %% Slide 9: The meaning of GDP - a bowl of pho
# Costs of the ingredients for ONE bowl (VND)
short_ribs = 12000
gold_sheet = 150000
wagyu_beef = 235000
goose_liver = 28000
truffle = 70000
others = 50000
services = 15000

cost_per_bowl = short_ribs + gold_sheet + wagyu_beef + goose_liver + truffle + others + services
print("Intermediate costs per bowl:", cost_per_bowl)

bowls = 10
price = 4000000

revenue = bowls * price
print("Revenue per day:", revenue)


# %% Slide 10: Value added
total_intermediate_costs = bowls * cost_per_bowl
print("Total intermediate costs:", total_intermediate_costs)

value_added = revenue - total_intermediate_costs
print("Total value added:", value_added)


# %% Slides 12-13: Cobb-Douglas production function and its logarithm
# GDP = A * K^alpha * L^beta   (in Python, ** means "to the power")
# Example numbers, only to check the log rule:
A = 2
K = 100
L = 50
alpha = 0.3
beta = 0.7

GDP = A * K**alpha * L**beta
print("GDP =", GDP)

# log(GDP) = log(A) + alpha*log(K) + beta*log(L)
print("log(GDP)                              =", np.log(GDP))
print("log(A) + alpha*log(K) + beta*log(L)   =", np.log(A) + alpha * np.log(K) + beta * np.log(L))


# %% Slide 15: Warm-up - regression with one regressor (class size)
# Numbers given on the slide
sXY = -8.16      # covariance of X and Y
sX2 = 3.58       # variance of X

beta1_hat = sXY / sX2
print("beta1_hat =", round(beta1_hat, 2))

# The OLS line on the graph: TestScore = 698.9 - 2.28 * STR
STR = 20
print("Predicted test score when STR = 20:", 698.9 - 2.28 * STR)

STR = 21
print("Predicted test score when STR = 21:", 698.9 - 2.28 * STR)
# One more student per teacher -> 2.28 points lower


# %% Slide 16: Warm-up - measures of fit
R2 = 0.051
print("STR explains about", R2 * 100, "% of the variance of test scores")


# %% Slides 18-20: The data in matrix form (Vietnam, 1970-1984)
# Columns: Y (GDP), K (capital), H (human capital), L (labour)
Y = np.array([42713.89, 44339.12, 45208.52, 44566.04, 45672.09,
              47036.03, 52209.30, 59290.04, 60339.19, 64392.47,
              62140.83, 65743.28, 71101.55, 76144.81, 82538.89])
K = np.array([47866.40, 49815.80, 51792.75, 53658.86, 55578.01,
              57552.59, 59897.32, 62748.80, 65566.07, 68608.54,
              71317.15, 74214.11, 77411.51, 80847.23, 84819.38])
H = np.array([1.49, 1.52, 1.54, 1.56, 1.59,
              1.61, 1.64, 1.66, 1.69, 1.72,
              1.74, 1.74, 1.75, 1.75, 1.76])
L = np.array([15.58, 15.75, 15.89, 16.57, 17.83,
              19.06, 19.09, 19.74, 20.53, 21.21,
              22.06, 22.69, 23.36, 24.06, 24.74])

# Slide 19: the vector y and the matrix X, in logs (as in the model on slide 13)
# np.log takes the natural logarithm of every number in the column
y = np.log(Y)
constant = np.ones(15)                      # a column of 1s (log A is the constant)
X = np.column_stack([constant, np.log(K), np.log(H), np.log(L)])    # put the columns side by side

print("Size of y:", y.shape)
print("Size of X:", X.shape)
print("First 3 rows of X:")
print(X[0:3])


# %% Slide 21: OLS in a nutshell - beta_hat = (X'X)^-1 X'y
beta_hat = np.linalg.inv(X.T @ X) @ X.T @ y
print("beta_hat (constant, log K, log H, log L) =")
print(beta_hat)

# Residuals: e = y - X b
e = y - X @ beta_hat
print("Residuals e =")
print(e)
# Note: the slide shows residuals from a longer data set,
# so its numbers are not the same as these.

# Sum of squared residuals: S = e'e
S = e.T @ e
print("S = e'e =", S)

# Slide 16 said: by construction of OLS, the residuals add up to 0
print("Sum of residuals:", round(np.sum(e), 4))


# %% Slide 22: Addition and subtraction
A = np.array([[1, 2],
              [3, 1]])
B = np.array([[2, -5],
              [4, 0]])

print("A + B =")
print(A + B)

print("A - B =")
print(A - B)

# Matrices must be conformable (same size) to add them.
C = np.array([[3, 4, 1],
              [6, 5, -3]])     # 2 rows, 3 columns
D = np.array([[0, 2],
              [-5, 8]])        # 2 rows, 2 columns

print("Size of C:", C.shape)
print("Size of D:", D.shape)
# Remove the # on the next line and run it: Python gives an error,
# because C + D is not well defined.
# print(C + D)


# %% Slide 23: Scalar multiplication
A = np.array([[2, 1],
              [3, 2]])

print("3A =")
print(3 * A)


# %% Slide 23: Matrix multiplication
A = np.array([[5, 1, 0],
              [2, 1, -1]])     # 2 x 3
B = np.array([[4, 3],
              [1, 1],
              [0, 2]])         # 3 x 2

# In Python, matrix multiplication uses the @ symbol (not *)
print("AB =")
print(A @ B)

# Check one element by hand: row 1 of A times column 1 of B
print("5(4) + 1(1) + 0(0) =", 5*4 + 1*1 + 0*0)


# %% Slide 24: Transposition
A = np.array([[2, 1, 3],
              [3, 1, 4]])

# .T gives the transpose
print("A transpose =")
print(A.T)

print("Transpose of the transpose =")
print(A.T.T)


# %% Slide 24: Transpose of a sum
A = np.array([[1, 2],
              [3, 0]])
B = np.array([[3, 1],
              [-1, 1]])

print("A + B =")
print(A + B)

print("(A + B) transpose =")
print((A + B).T)

print("A transpose + B transpose =")
print(A.T + B.T)


# %% Slide 25: Transpose of a product
A = np.array([[1, 0, 0],
              [0, 0, 1]])
B = np.array([[4, 3],
              [1, 1],
              [0, 2]])

print("AB =")
print(A @ B)

print("(AB) transpose =")
print((A @ B).T)

print("B transpose =")
print(B.T)

print("A transpose =")
print(A.T)

print("B transpose times A transpose =")
print(B.T @ A.T)


# %% Slide 26: Identity matrix
# np.eye(3) is the 3 x 3 identity matrix
I3 = np.eye(3)
print("I3 =")
print(I3)

# Any 3 x 3 matrix B
B = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print("I3 x B =")
print(I3 @ B)


# %% Slide 27: Idempotent matrix
B = (1/6) * np.array([[1, -2, 1],
                      [-2, 4, -2],
                      [1, -2, 1]])

print("B =")
print(B)

print("B x B =")
print(B @ B)

print("B x B x B =")
print(B @ B @ B)
# All three are the same, so B is idempotent.


# %% Slide 27: Partitioned matrices
# Four small blocks for A
A11 = np.array([[1, 2],
                [3, 4]])
A12 = np.array([[5],
                [6]])
A21 = np.array([[7, 8]])
A22 = np.array([[9]])

# Four small blocks for B
B11 = np.array([[1, 0],
                [0, 1]])
B12 = np.array([[2],
                [3]])
B21 = np.array([[4, 5]])
B22 = np.array([[6]])

# np.block puts the blocks together into one big matrix
A = np.block([[A11, A12],
              [A21, A22]])
B = np.block([[B11, B12],
              [B21, B22]])

print("A =")
print(A)
print("B =")
print(B)

# Multiply block by block, as on the slide
AB_blocks = np.block([[A11 @ B11 + A12 @ B21, A11 @ B12 + A12 @ B22],
                      [A21 @ B11 + A22 @ B21, A21 @ B12 + A22 @ B22]])

print("A x B, block by block =")
print(AB_blocks)

print("A x B, directly =")
print(A @ B)


# %% Slides 28-29: The matrix A, its minors and cofactors
A = np.array([[1, 2, 3],
              [0, 1, -1],
              [1, 2, 1]])

# np.linalg.det gives the determinant.
# round(..., 2) only removes tiny rounding errors.

# Minor M11: delete row 1 and column 1 of A
M11 = round(np.linalg.det(np.array([[1, -1], [2, 1]])), 2)
M12 = round(np.linalg.det(np.array([[0, -1], [1, 1]])), 2)
M13 = round(np.linalg.det(np.array([[0, 1], [1, 2]])), 2)

M21 = round(np.linalg.det(np.array([[2, 3], [2, 1]])), 2)
M22 = round(np.linalg.det(np.array([[1, 3], [1, 1]])), 2)
M23 = round(np.linalg.det(np.array([[1, 2], [1, 2]])), 2)

M31 = round(np.linalg.det(np.array([[2, 3], [1, -1]])), 2)
M32 = round(np.linalg.det(np.array([[1, 3], [0, -1]])), 2)
M33 = round(np.linalg.det(np.array([[1, 2], [0, 1]])), 2)

print("M11 =", M11, "  M12 =", M12, "  M13 =", M13)
print("M21 =", M21, "  M22 =", M22, "  M23 =", M23)
print("M31 =", M31, "  M32 =", M32, "  M33 =", M33)

# Cofactor: C_ij = (-1)^(i+j) * M_ij
C = np.array([[(-1)**2 * M11, (-1)**3 * M12, (-1)**4 * M13],
              [(-1)**3 * M21, (-1)**4 * M22, (-1)**5 * M23],
              [(-1)**4 * M31, (-1)**5 * M32, (-1)**6 * M33]])

print("Cofactor matrix C =")
print(C)


# %% Slide 30: Determinant of A
# Expand along row 2:  a21*C21 + a22*C22 + a23*C23
print("Along row 2:   ", 0*4 + 1*(-2) + (-1)*0)

# Expand along column 1:  a11*C11 + a21*C21 + a31*C31
print("Along column 1:", 1*3 + 0*4 + 1*(-5))

# Python can do it directly
print("np.linalg.det: ", round(np.linalg.det(A), 2))


# %% Slide 31: Adjoint matrix and the inverse
# The adjoint is the transpose of the cofactor matrix
adjA = C.T
print("adj(A) =")
print(adjA)

detA = round(np.linalg.det(A), 2)

A_inv = (1 / detA) * adjA
print("Inverse of A =")
print(A_inv)

# Verification: A times its inverse gives the identity matrix
print("A x inverse of A =")
print(A @ A_inv)

# Python can also compute the inverse directly
print("np.linalg.inv(A) =")
print(np.linalg.inv(A))


# %% Slide 32: Inverse by Gaussian elimination
# Augmented matrix [A | I]. We use decimals (1.0) so we can divide.
M = np.array([[1.0, 2, 3, 1, 0, 0],
              [0.0, 1, -1, 0, 1, 0],
              [1.0, 2, 1, 0, 0, 1]])
print("Start [A | I] =")
print(M)

# Note: Python may print -0. ; this is simply 0.
# Python counts rows from 0: M[0] is row 1, M[1] is row 2, M[2] is row 3

# Step 1: subtract row 1 from row 3
M[2] = M[2] - M[0]
print("Step 1:")
print(M)

# Step 2: divide row 3 by -2
M[2] = M[2] / -2
print("Step 2:")
print(M)

# Step 3: add row 3 to row 2
M[1] = M[1] + M[2]
print("Step 3:")
print(M)

# Step 4: subtract 3 times row 3 from row 1
M[0] = M[0] - 3 * M[2]
print("Step 4:")
print(M)

# Step 5: subtract 2 times row 2 from row 1
M[0] = M[0] - 2 * M[1]
print("Step 5:")
print(M)

# The right half (columns 4 to 6) is the inverse
print("Inverse of A =")
print(M[:, 3:6])


# %% Slides 33-34: Properties of the inverse
A = np.array([[1, 2, 3],
              [0, 1, -1],
              [1, 2, 1]])
B = np.array([[2, 0, 1],
              [1, 3, 0],
              [0, 1, 1]])

# (AB)^-1 = B^-1 A^-1
print("Inverse of AB =")
print(np.linalg.inv(A @ B))
print("Inverse of B times inverse of A =")
print(np.linalg.inv(B) @ np.linalg.inv(A))

# The inverse of the inverse is A
print("Inverse of the inverse of A =")
print(np.linalg.inv(np.linalg.inv(A)))

# Inverse of the transpose = transpose of the inverse
print("Inverse of A transpose =")
print(np.linalg.inv(A.T))
print("Transpose of inverse of A =")
print(np.linalg.inv(A).T)

# Slide 34: determinant of the inverse = 1 / determinant of A
print("det of inverse of A =", round(np.linalg.det(np.linalg.inv(A)), 2))
print("1 / det of A        =", round(1 / np.linalg.det(A), 2))


# %% Slide 35: Derivative as the slope of the secant line
# The function in the graph: f(x) = -x^2 + 4, at the point x = -3
x = -3

# Slope of the secant = ( f(x + dx) - f(x) ) / dx
dx = 1
print("dx = 1      slope =", round(((-(x + dx)**2 + 4) - (-x**2 + 4)) / dx, 4))

dx = 0.1
print("dx = 0.1    slope =", round(((-(x + dx)**2 + 4) - (-x**2 + 4)) / dx, 4))

dx = 0.01
print("dx = 0.01   slope =", round(((-(x + dx)**2 + 4) - (-x**2 + 4)) / dx, 4))

dx = 0.001
print("dx = 0.001  slope =", round(((-(x + dx)**2 + 4) - (-x**2 + 4)) / dx, 4))

# As dx gets smaller, the slope gets close to f'(-3) = -2(-3) = 6


# %% Slide 35: Graph of the secant lines
xs = np.linspace(-5, 5, 200)       # 200 points between -5 and 5
ys = -xs**2 + 4

plt.plot(xs, ys, "b", label="f(x) = -x^2 + 4")
plt.plot(xs, -5 + 1 * (xs + 3), "--", color="purple", label="secant, dx = 5")
plt.plot(xs, -5 + 2 * (xs + 3), "--", color="orange", label="secant, dx = 4")
plt.plot(xs, -5 + 4 * (xs + 3), "--", color="green", label="secant, dx = 2")
plt.plot(xs, -5 + 6 * (xs + 3), "--", color="red", label="tangent at A")
plt.plot(-3, -5, "kx")
plt.text(-3.4, -4, "A")
plt.axhline(0, color="black")
plt.axvline(0, color="black")
plt.legend()
plt.show()


# %% Slide 36: Tangent lines at x = -2, 0, 2
plt.plot(xs, ys, "b", label="Quadratic curve: y = -x^2 + 4")
plt.plot(xs, 0 + 4 * (xs + 2), "--", color="green", label="Tangent at x = -2")
plt.plot(xs, 4 + 0 * xs, "--", color="red", label="Tangent at x = 0 (horizontal)")
plt.plot(xs, 0 - 4 * (xs - 2), "--", color="purple", label="Tangent at x = 2")
plt.plot([-2, 0, 2], [0, 4, 0], "kx")
plt.axhline(0, color="black")
plt.axvline(0, color="black")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Quadratic Curve and Tangent Lines")
plt.legend()
plt.show()

# At x = 0: f'(0) = 0 and f''(0) = -2 < 0, so x = 0 is a maximum.


# %% Slide 40: Positive semi-definite? Leading minors are not enough
Q = np.array([[0, 0],
              [0, -1]])

# Leading principal minors
print("1st leading minor:", Q[0, 0])
print("2nd leading minor:", round(np.linalg.det(Q), 2))

# Eigenvalues (eigvalsh: eigenvalues of a symmetric matrix)
print("Eigenvalues:", np.linalg.eigvalsh(Q))

# One eigenvalue is -1 (negative), so Q is NOT positive semi-definite,
# even though both leading minors are 0.


# %% Slide 41: Saddle point - z = x^2 - y^2
x = np.linspace(-2, 2, 50)
y_values = np.linspace(-2, 2, 50)
Xg, Yg = np.meshgrid(x, y_values)     # a grid of (x, y) points
Z = Xg**2 - Yg**2

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot_surface(Xg, Yg, Z, cmap="coolwarm", alpha=0.7)
ax.plot(x, 0 * x, x**2, color="black")            # along y = 0: goes up
ax.plot(0 * x, y_values, -y_values**2, color="green")   # along x = 0: goes down
ax.scatter(0, 0, 0, color="red", s=50)            # the saddle point
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Hyperbolic Paraboloid with Saddle Point and Crossing Lines")
plt.show()

# The Hessian of z = x^2 - y^2 has one positive and one negative eigenvalue
Hessian = np.array([[2, 0],
                    [0, -2]])
print("Eigenvalues of the Hessian:", np.linalg.eigvalsh(Hessian))
print("det(H) =", round(np.linalg.det(Hessian), 2), "< 0  -> saddle point")


# %% Slide 42: Derivative of Ax with respect to x
A = np.array([[1, 2],
              [3, 4]])
x = np.array([1, 1])

print("Ax =", A @ x)

# Increase x1 by 1: Ax changes by the 1st column of A
print("Change when x1 goes up by 1:", A @ np.array([2, 1]) - A @ x)

# Increase x2 by 1: Ax changes by the 2nd column of A
print("Change when x2 goes up by 1:", A @ np.array([1, 2]) - A @ x)


# %% Slide 45: Derivative of x'Ax with respect to x is (A + A')x
A = np.array([[1, 2],
              [3, 4]])
x = np.array([1.0, 2.0])

print("Formula (A + A')x =", (A + A.T) @ x)

# Check with a small change h, like the secant slope on slide 35
h = 0.0001
f = x.T @ A @ x

x_new = np.array([1.0 + h, 2.0])                  # change x1 a little
print("Slope for x1:", round((x_new.T @ A @ x_new - f) / h, 2))

x_new = np.array([1.0, 2.0 + h])                  # change x2 a little
print("Slope for x2:", round((x_new.T @ A @ x_new - f) / h, 2))


# %% Slide 47: Back to the model - the normal equations X'X b = X'y
# Use the GDP data again, in logs (y and X from slides 18-20)
y = np.log(Y)
X = np.column_stack([constant, np.log(K), np.log(H), np.log(L)])
beta_hat = np.linalg.inv(X.T @ X) @ X.T @ y

print("X'X b =", np.round(X.T @ X @ beta_hat, 4))
print("X'y   =", np.round(X.T @ y, 4))

# First-order condition (4): -2X'y + 2X'X b = 0
# (rounded: Python may show tiny rounding errors)
print("-2X'y + 2X'X b =", np.round(-2 * X.T @ y + 2 * X.T @ X @ beta_hat, 4))


# %% Slide 49: y = beta1 + beta2*K + beta3*L + error
# In logs: log(GDP) = log A + alpha*log(K) + beta*log(L) + error
X2 = np.column_stack([constant, np.log(K), np.log(L)])
b2 = np.linalg.inv(X2.T @ X2) @ X2.T @ y

print("beta1 (constant) =", b2[0])
print("beta2 (alpha, K) =", b2[1])
print("beta3 (beta, L)  =", b2[2])
