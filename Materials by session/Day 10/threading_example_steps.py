# BOEK - Threading example (Johnston & DiNardo, Ch. 3, Example 3.3)
# PART A: every step by hand.   PART B: the same with built-in functions.
# pip install numpy scipy statsmodels

import numpy as np
np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------- data
y = np.array([3, 1, 8, 3, 5], dtype=float)
X = np.array([[1, 3, 5],
              [1, 1, 4],
              [1, 5, 6],
              [1, 2, 4],
              [1, 4, 6]], dtype=float)
n = 5
K = 3
alpha = 0.05

# ====================================================================
# PART A: BY HAND
# ====================================================================

# ---------------------------------------------------------------- 1.1 normal equations
XtX = X.T @ X
Xty = X.T @ y
print("X'X =\n", XtX)
print("X'y =", Xty)

# ---------------------------------------------------------------- 1.2 Gaussian elimination on [X'X | X'y]
row1 = np.array([XtX[0, 0], XtX[0, 1], XtX[0, 2], Xty[0]])
row2 = np.array([XtX[1, 0], XtX[1, 1], XtX[1, 2], Xty[1]])
row3 = np.array([XtX[2, 0], XtX[2, 1], XtX[2, 2], Xty[2]])

row2 = row2 - 3 * row1          # 3 = 15/5
row3 = row3 - 5 * row1          # 5 = 25/5
row3 = row3 - 0.6 * row2        # 0.6 = 6/10
print("After elimination:\n", np.array([row1, row2, row3]))

# back substitution, from the bottom up
b3 = row3[3] / row3[2]
b2 = (row2[3] - row2[2] * b3) / row2[1]
b1 = (row1[3] - row1[1] * b2 - row1[2] * b3) / row1[0]
b = np.array([b1, b2, b3])
print("b =", b)

# ---------------------------------------------------------------- 1.3 fitted values and residuals
y_hat = X @ b
e = y - y_hat
print("y_hat =", y_hat)
print("e     =", e)
print("X'e   =", X.T @ e)         # must be zero

# ---------------------------------------------------------------- 1.4 goodness of fit
y_bar = np.sum(y) / n
TSS = np.sum((y - y_bar)**2)
RSS = e @ e
ESS = TSS - RSS
R2 = ESS / TSS
R2_adj = 1 - (RSS / (n - K)) / (TSS / (n - 1))
print("TSS =", TSS, " ESS =", ESS, " RSS =", RSS)
print("R2 =", R2, " adjusted R2 =", R2_adj)

# ---------------------------------------------------------------- 2.1 inverse: adjugate method
A = XtX

# step 1: minors (delete row i and column j, then ad - bc)
m11 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]
m12 = A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0]
m13 = A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]
m21 = A[0, 1] * A[2, 2] - A[0, 2] * A[2, 1]
m22 = A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]
m23 = A[0, 0] * A[2, 1] - A[0, 1] * A[2, 0]
m31 = A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1]
m32 = A[0, 0] * A[1, 2] - A[0, 2] * A[1, 0]
m33 = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
minors = np.array([[m11, m12, m13],
                   [m21, m22, m23],
                   [m31, m32, m33]])
print("Minors =\n", minors)

# step 2: cofactors (apply the signs)
signs = np.array([[ 1, -1,  1],
                  [-1,  1, -1],
                  [ 1, -1,  1]])
C = signs * minors                # element by element, not a matrix product
print("Cofactors =\n", C)

# step 3: determinant (expand along the first row)
det = A[0, 0] * C[0, 0] + A[0, 1] * C[0, 1] + A[0, 2] * C[0, 2]
print("det =", det)

# steps 4 and 5: adjugate = transpose of C, then divide by the determinant
adj = C.T
S = adj / det
print("(X'X)^(-1) =\n", S)

# step 6: check
print("X'X times its inverse =\n", A @ S)
print("b = S X'y =", S @ Xty)     # same as in 1.2

# ---------------------------------------------------------------- 2.2 error variance
df = n - K
s2 = RSS / df
print("s2 =", s2, " s =", np.sqrt(s2))

# ---------------------------------------------------------------- 2.3 variance-covariance matrix
V = s2 * S
se1 = np.sqrt(V[0, 0])
se2 = np.sqrt(V[1, 1])
se3 = np.sqrt(V[2, 2])
print("Var(b) =\n", V)
print("se =", se1, se2, se3)

# ---------------------------------------------------------------- 2.4 collinearity
x2 = X[:, 1] - np.sum(X[:, 1]) / n    # deviations from the mean
x3 = X[:, 2] - np.sum(X[:, 2]) / n
yd = y - y_bar
r23_sq = (x2 @ x3)**2 / ((x2 @ x2) * (x3 @ x3))
print("r23 squared =", r23_sq, " variance inflation =", 1 / (1 - r23_sq))
print("Var(b3) =", s2 / ((x3 @ x3) * (1 - r23_sq)))

# ---------------------------------------------------------------- 3.0 critical values
# With 2 degrees of freedom the t and F integrals have exact solutions:
#   P(|t| > c)   = 1 - c / sqrt(2 + c^2)     for t(2)
#   P(F > c)     = 1 / (1 + c)               for F(2,2)
# Set each one equal to alpha and solve for c. (ONLY valid when n - K = 2.)
t_crit = (1 - alpha) * np.sqrt(2 / (1 - (1 - alpha)**2))
F_crit_12 = t_crit**2                 # F(1,2) is the square of t(2)
F_crit_22 = (1 - alpha) / alpha
print("t crit =", t_crit, " F crit(1,2) =", F_crit_12, " F crit(2,2) =", F_crit_22)

# ---------------------------------------------------------------- t-statistics of the three coefficients
t1 = b1 / se1
t2 = b2 / se2
t3 = b3 / se3
p1 = 1 - abs(t1) / np.sqrt(2 + t1**2)
p2 = 1 - abs(t2) / np.sqrt(2 + t2**2)
p3 = 1 - abs(t3) / np.sqrt(2 + t3**2)
print("t =", t1, t2, t3)
print("p =", p1, p2, p3)

# ---------------------------------------------------------------- 3.1 H0: beta3 = 0
print("3.1  t =", t3, " p =", p3, " reject?", abs(t3) > t_crit)

# the same by two regressions: leave out x3
RSS_r = yd @ yd - (x2 @ yd)**2 / (x2 @ x2)
F_31 = ((RSS_r - RSS) / 1) / (RSS / df)
print("     RSS_r =", RSS_r, " F =", F_31, " t^2 =", t3**2, " reject?", F_31 > F_crit_12)

# ---------------------------------------------------------------- 3.2 H0: beta3 = -1, and the 95% interval
t_32 = (b3 - (-1)) / se3
p_32 = 1 - abs(t_32) / np.sqrt(2 + t_32**2)
print("3.2  t =", t_32, " p =", p_32, " reject?", abs(t_32) > t_crit)
print("     95% CI for beta3: [", b3 - t_crit * se3, ",", b3 + t_crit * se3, "]")

# ---------------------------------------------------------------- 3.3 H0: beta2 + beta3 = 0
var_sum = V[1, 1] + V[2, 2] + 2 * V[1, 2]     # the covariance is needed
t_33 = (b2 + b3) / np.sqrt(var_sum)
p_33 = 1 - abs(t_33) / np.sqrt(2 + t_33**2)
print("3.3  Var(b2+b3) =", var_sum, " t =", t_33, " p =", p_33, " reject?", abs(t_33) > t_crit)

# ---------------------------------------------------------------- 3.4 H0: beta2 = beta3 = 0
F_34 = (ESS / (K - 1)) / (RSS / df)
p_34 = 1 / (1 + F_34)
print("3.4  F =", F_34, " p =", p_34, " reject?", F_34 > F_crit_22)

# ---------------------------------------------------------------- 4 prediction at x2 = x3 = 10
c = np.array([1, 10, 10], dtype=float)
y_f = c @ b
h = c @ S @ c
se_mean = np.sqrt(s2 * h)             # for E[y]
se_new = np.sqrt(s2 * (1 + h))        # for y itself: add the new error
print("4    prediction =", y_f, " c'(X'X)^(-1)c =", h)
print("     95% for E[y]: [", y_f - t_crit * se_mean, ",", y_f + t_crit * se_mean, "]")
print("     95% for y:    [", y_f - t_crit * se_new, ",", y_f + t_crit * se_new, "]")

# ====================================================================
# PART B: BUILT-IN FUNCTIONS
# ====================================================================
import statsmodels.api as sm
from scipy import stats

# ---------------------------------------------------------------- matrix algebra
print("\ndet =", np.linalg.det(X.T @ X))
print("inverse =\n", np.linalg.inv(X.T @ X))
print("b =", np.linalg.solve(X.T @ X, X.T @ y))

# ---------------------------------------------------------------- the regression
model = sm.OLS(y, X).fit()            # X already contains the column of ones
print("b      =", model.params)
print("y_hat  =", model.fittedvalues)
print("e      =", model.resid)
print("TSS =", model.centered_tss, " ESS =", model.ess, " RSS =", model.ssr)
print("R2 =", model.rsquared, " adjusted R2 =", model.rsquared_adj)
print("s2     =", model.mse_resid)
print("Var(b) =\n", model.cov_params())
print("se     =", model.bse)
print("t      =", model.tvalues)
print("p      =", model.pvalues)
print("95% CI =\n", model.conf_int(alpha=0.05))

# ---------------------------------------------------------------- critical values
print("t crit      =", stats.t.ppf(1 - alpha / 2, df))
print("F crit(1,2) =", stats.f.ppf(1 - alpha, 1, df))
print("F crit(2,2) =", stats.f.ppf(1 - alpha, 2, df))

# ---------------------------------------------------------------- p-values from the CDF
print("p of t3     =", 2 * (1 - stats.t.cdf(abs(t3), df)))
print("p of F(2,2) =", 1 - stats.f.cdf(F_34, 2, df))

# ---------------------------------------------------------------- the four tests: (R, r) means R beta = r
print("3.1\n", model.t_test(([0, 0, 1], 0)))
print("3.2\n", model.t_test(([0, 0, 1], -1)))
print("3.3\n", model.t_test(([0, 1, 1], 0)))
print("3.4\n", model.f_test([[0, 1, 0], [0, 0, 1]]))

# 3.1 by two regressions
restricted = sm.OLS(y, X[:, [0, 1]]).fit()
print("3.1 (F, p, q) =", model.compare_f_test(restricted))

# ---------------------------------------------------------------- prediction
# mean_ci = interval for E[y],  obs_ci = interval for y
print(model.get_prediction([[1, 10, 10]]).summary_frame(alpha=0.05).T)
