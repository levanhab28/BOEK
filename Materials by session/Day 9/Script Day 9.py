import os 
import sys
import numpy as np 
# Add the directory to sys.path
sys.path.append(r'D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Software Instructions')
# Set working directory
os.chdir(r'D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Materials by session\Day 5')
import statsmodels.api as sm
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from boek_reg import boekols


path = r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Ready to teach\Day 9-10\Session 9.dta"
df = pd.read_stata(path).astype(float)

y = df["lw"]
X = df[["iq", "s", "expr", "tenure", "rns", "smsa",
        "_Iyear_67", "_Iyear_68", "_Iyear_69",
        "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X = sm.add_constant(X)

model1  = sm.OLS(y, X).fit()
print(model1.summary())

model2 = boekols(y,X)
"""
log of variables
""" 
df["wage"] = np.exp(df["lw"])
print(df[["lw", "wage"]].describe())
from boek_tab import tab 
tab(df,'lw')

###############################################################################
#Graph
lw = df["lw"]
wage = np.exp(lw)
# Figure 1: wage
x = np.linspace(wage.min(), wage.max(), 100)
plt.hist(wage, bins=30, density=True)
plt.plot(x, norm.pdf(x, wage.mean(), wage.std()))
plt.title("Wage")
plt.show()

# Figure 2: log wage
x = np.linspace(lw.min(), lw.max(), 100)
plt.hist(lw, bins=30, density=True)
plt.plot(x, norm.pdf(x, lw.mean(), lw.std()))
plt.title("Log wage")
plt.show()

print(wage.skew())
print(lw.skew())
"""
LEVERAGE 
"""
#EXAMPLE
# Ten ordinary points
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y1 = np.array([2.4, 3.1, 3.2, 4.3, 4.2, 5.1, 5.6, 5.8, 6.7, 6.9])

# One influential point: unusual x and unusual y
x_new = 18
y_new = 3

# Regression line without the point
b1, b0 = np.polyfit(x, y1, 1)

# Regression line with the point
c1, c0 = np.polyfit(np.append(x, x_new), np.append(y1, y_new), 1)

# Graph
line = np.array([0, 19])
plt.figure(figsize=(9, 5))
plt.scatter(x, y1, color="gray")
plt.scatter(x_new, y_new, color="firebrick", s=80, label="Influential point")
plt.plot(line, b0 + b1 * line, color="steelblue", linestyle="--", label="Line without the point")
plt.plot(line, c0 + c1 * line, color="firebrick", label="Line with the point")
plt.xlabel("x")
plt.ylabel("y")
plt.title("One influential point pulls the regression line")
plt.legend()
plt.show()

print(b1)     # slope without the point
print(c1)     # slope with the point

#APPLICATION 
from scipy.stats import t

y_hat = model1.fittedvalues
epsilon_hat = y - y_hat
n = X.shape[0]                   # number of observations
K = X.shape[1]                   # number of coefficients, with the constant

# Leverage h_tt: the diagonal of the projection matrix P
Xm = X.to_numpy()
P = Xm @ np.linalg.inv(Xm.T @ Xm) @ Xm.T
h_tt = np.diag(P)

# Studentized residuals epsilon(t)
RSS_t = epsilon_hat @ epsilon_hat - epsilon_hat**2 / (1 - h_tt)
sigma_hat_t = np.sqrt(RSS_t / (n - 1 - K))
epsilon_t = epsilon_hat / np.sqrt(1 - h_tt) / sigma_hat_t

# Graph of studentized error terms 
t_c = t.ppf(0.975, n - 1 - K)
outside = np.abs(epsilon_t) > t_c
inside = np.abs(epsilon_t) <= t_c

plt.figure(figsize=(10, 5.5))

# Points: blue inside the lines, red outside
plt.scatter(y_hat[inside], epsilon_t[inside], s=20, color="steelblue", alpha=0.7, label="Inside the lines")
plt.scatter(y_hat[outside], epsilon_t[outside], s=30, color="firebrick", label="Outside the lines (36 of 758)")

# Horizontal lines
plt.axhline(0, color="black", linewidth=1)
plt.axhline(t_c, color="black", linestyle="--", linewidth=1)
plt.axhline(-t_c, color="black", linestyle="--", linewidth=1)

# Names of the five largest points
plt.text(y_hat[629] + 0.02, epsilon_t[629], "row 629", va="center")
plt.text(y_hat[543] + 0.02, epsilon_t[543], "row 543", va="center")
plt.text(y_hat[743] + 0.02, epsilon_t[743], "row 743", va="center")
plt.text(y_hat[489] + 0.02, epsilon_t[489], "row 489", va="center")
plt.text(y_hat[307] - 0.02, epsilon_t[307], "row 307", va="center", ha="right")

# Title and labels
plt.title(r"Studentized residuals $\varepsilon(t)$, OLS wage regression (dashed lines: 5% critical values, $\pm$1.96)")
plt.xlabel(r"$\hat{y}_t$ (fitted values of lw)")
plt.ylabel(r"$\varepsilon(t)$")
plt.ylim(-4.6, 4.2)
plt.legend(loc="lower left", ncol=2, frameon=False)
plt.tight_layout()
plt.show()

# Observations outside the red lines
outside = np.abs(epsilon_t) > t_c
print(outside.sum())
print(epsilon_t[outside].sort_values())

#Influential observations 

high = h_tt > 2 * K / n              # high leverage

plt.figure(figsize=(10, 5.5))
plt.scatter(y_hat, epsilon_hat, s=20, color="lightgray", label="Other observations")
plt.scatter(y_hat[high], epsilon_hat[high], s=40, color="firebrick", label="High leverage")
plt.axhline(0, color="black", linewidth=1)

plt.xlabel(r"$\hat{y}$")
plt.ylabel(r"$\hat{\varepsilon}$")
plt.title("Residuals and fitted values")
plt.legend()
plt.tight_layout()
plt.show()

h_tt = pd.Series(h_tt, index=X.index)
h_c = 2 * K / n                      # rule of thumb: twice the average leverage

high = h_tt > h_c                                  # high leverage
influential = high & (np.abs(epsilon_t) > t_c)     # high leverage and large residual

plt.figure(figsize=(10, 5.5))
plt.scatter(h_tt, epsilon_t, s=20, color="lightgray", label="Other observations")
plt.scatter(h_tt[high], epsilon_t[high], s=30, color="darkorange", label="High leverage")
plt.scatter(h_tt[influential], epsilon_t[influential], s=50, color="firebrick", label="High leverage and large residual")

plt.axvline(h_c, color="black", linestyle="--", linewidth=1)
plt.axhline(t_c, color="black", linestyle="--", linewidth=1)
plt.axhline(-t_c, color="black", linestyle="--", linewidth=1)

plt.xlabel(r"Leverage $h_{tt}$")
plt.ylabel(r"$\varepsilon(t)$")
plt.title("Leverage and studentized residuals")
plt.legend()
plt.tight_layout()
plt.show()

print(high.sum())            # number of high-leverage points
print(influential.sum())     # number of points that are both
print(h_tt.sort_values(ascending=False).head())

# Built-in function
influence = model1.get_influence()
h_tt_builtin = influence.hat_matrix_diag
epsilon_t_builtin = influence.resid_studentized_external

# Compare with the calculation by hand
print(epsilon_t.head())
print(epsilon_t_builtin[:5])
print(np.allclose(epsilon_t, epsilon_t_builtin))     # True = the same


"""
NON-LINEAR 
"""
# Keep people with experience above 0, because log(0) does not exist
df2 = df[df["expr"] > 0].copy()
df2["ln_expr"] = np.log(df2["expr"])
df2["wage"] = np.exp(df2["lw"])

X2 = df2[["iq", "s", "ln_expr", "tenure", "rns", "smsa",
          "_Iyear_67", "_Iyear_68", "_Iyear_69",
          "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X2 = sm.add_constant(X2)

# Log-log
y_loglog = df2["lw"]
model_loglog = boekols(y_loglog, X2)

# Linear-log
y_linlog = df2["wage"]
model_linlog = boekols(y_linlog, X2)

##############################################################################
#Interaction
df["expr2"] = df["expr"]**2

y = df["lw"]
X3 = df[["iq", "s", "expr", "expr2", "tenure", "rns", "smsa",
         "_Iyear_67", "_Iyear_68", "_Iyear_69",
         "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X3 = sm.add_constant(X3)

model3 = boekols(y, X3)

# Same model with robust standard errors, needed for the tests
model_quad = sm.OLS(y, X3).fit(cov_type="HC1", use_t=True)
b1 = model_quad.params["expr"]
b2 = model_quad.params["expr2"]

# Effect of one more year of experience
print(b1 * 1 + b2 * (2**2 - 1**2))     # from 1 to 2 years
print(b1 * 1 + b2 * (6**2 - 5**2))     # from 5 to 6 years

# The same effects with their standard errors
print(model_quad.t_test("expr + 3*expr2 = 0"))
print(model_quad.t_test("expr + 11*expr2 = 0"))

# Is the relationship linear? H0: beta_2 = 0
print(model_quad.t_test("expr2 = 0"))


# Dummy interaction
df["rns_smsa"] = df["rns"] * df["smsa"]

y = df["lw"]
X4 = df[["iq", "s", "expr", "tenure", "rns", "smsa", "rns_smsa",
         "_Iyear_67", "_Iyear_68", "_Iyear_69",
         "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X4 = sm.add_constant(X4)

model4 = boekols(y, X4)

# Same model with robust standard errors, needed for the tests
model_inter = sm.OLS(y, X4).fit(cov_type="HC1", use_t=True)

# Effect of living in the South
print(model_inter.t_test("rns = 0"))                # outside a metropolitan area
print(model_inter.t_test("rns + rns_smsa = 0"))     # in a metropolitan area

# Effect of living in a metropolitan area
print(model_inter.t_test("smsa = 0"))               # outside the South
print(model_inter.t_test("smsa + rns_smsa = 0"))    # in the South

"""
RAMSEY RESET TEST
"""
from scipy.stats import f
from statsmodels.stats.diagnostic import linear_reset

# Step 1: base model
y = df["lw"]
X = df[["iq", "s", "expr", "tenure", "rns", "smsa",
        "_Iyear_67", "_Iyear_68", "_Iyear_69",
        "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X = sm.add_constant(X)
model1 = sm.OLS(y, X).fit()
y_hat = model1.fittedvalues

# Step 2: add the powers of y_hat
X_ramsey = X.copy()
X_ramsey["y_hat2"] = y_hat**2
X_ramsey["y_hat3"] = y_hat**3
X_ramsey["y_hat4"] = y_hat**4
model_ramsey = sm.OLS(y, X_ramsey).fit()

# Step 3: F-test, H0: gamma1 = gamma2 = gamma3 = 0
RSS_r = model1.ssr              # restricted: base model
RSS_u = model_ramsey.ssr        # unrestricted: with the powers
q = 3                           # number of restrictions
n = X_ramsey.shape[0]
K = X_ramsey.shape[1]           # 13 + 3 = 16

F = ((RSS_r - RSS_u) / q) / (RSS_u / (n - K))
p_value = 1 - f.cdf(F, q, n - K)
print(F)
print(p_value)

# Built-in function
print(linear_reset(model1, power=4, use_f=True))

# Using F-test
# H0: gamma1 = gamma2 = gamma3 = 0
print(model_ramsey.f_test("y_hat2 = 0, y_hat3 = 0, y_hat4 = 0"))
# One row for each restriction, one column for each coefficient
R = np.zeros((3, 16))
R[0, 13] = 1      # gamma1: y_hat2
R[1, 14] = 1      # gamma2: y_hat3
R[2, 15] = 1      # gamma3: y_hat4

print(model_ramsey.f_test(R))

"""
VIF
"""
# Step 1: regress iq on all the other regressors
x_k = df["iq"]
X_k = df[["s", "expr", "tenure", "rns", "smsa",
          "_Iyear_67", "_Iyear_68", "_Iyear_69",
          "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X_k = sm.add_constant(X_k)
model_iq = sm.OLS(x_k, X_k).fit()

# Step 2: R-squared of this regression
R2_k = model_iq.rsquared
print(R2_k)

# Step 3: VIF
VIF_iq = 1 / (1 - R2_k)
print(VIF_iq)

# Step 4: check the slide formula with the standard error of iq
TSS_k = ((x_k - x_k.mean())**2).sum()
sigma2_hat = model1.ssr / (758 - 13)
print(np.sqrt(sigma2_hat / ((1 - R2_k) * TSS_k)))    # by the formula
print(model1.bse["iq"])                              # from the regression

# Built-in

X_all = X.drop(columns="const")
VIF = np.diag(np.linalg.inv(X_all.corr()))
print(pd.Series(VIF, index=X_all.columns))

# Condition number
# Step 1: inverse of X'X
Xm = X.to_numpy()
XtX_inv = np.linalg.inv(Xm.T @ Xm)

# Step 2: eigenvalues of the inverse
eigenvalues = np.linalg.eigvalsh(XtX_inv)
print(eigenvalues)

# Step 3: condition number
kappa = np.sqrt(eigenvalues.max() / eigenvalues.min())
print(kappa)

# Check with the built-in value
print(model1.condition_number)
"""
Then scale the columns. κ depends on the units: iq is around 100 and the 
dummies are 0 or 1, which alone makes κ large. So divide each column by its 
length before judging multicollinearity
"""
X_scaled = Xm / np.sqrt((Xm**2).sum(axis=0))
XtX_inv_scaled = np.linalg.inv(X_scaled.T @ X_scaled)
eigenvalues_scaled = np.linalg.eigvalsh(XtX_inv_scaled)

kappa_scaled = np.sqrt(eigenvalues_scaled.max() / eigenvalues_scaled.min())
print(kappa_scaled)

"""
HETEROSKEDASTICITY
"""
from scipy.stats import chi2
from statsmodels.stats.diagnostic import het_breuschpagan, het_white

# 1. Create the data: the standard deviation of the error grows with x
np.random.seed(23)
n_d = 100
x_d = np.random.uniform(0, 10, n_d)
sigma_d = 0.1 * x_d**2 + 0.5
epsilon_d = np.random.normal(0, sigma_d)
y_d = 5 + 2.5 * x_d + epsilon_d

# 2. OLS
X_d = sm.add_constant(x_d)
model_ols = sm.OLS(y_d, X_d).fit()
print(model_ols.summary())

# 3. Graph: residuals against fitted values
plt.scatter(model_ols.fittedvalues, model_ols.resid, color="blue", alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel(r"$\hat{y}$")
plt.ylabel(r"$\hat{\varepsilon}$")
plt.show()

# 4. Breusch-Pagan test, step by step
epsilon_hat2 = model_ols.resid**2               # squared residuals
model_bp = sm.OLS(epsilon_hat2, X_d).fit()      # regress them on X
LM = n_d * model_bp.rsquared                    # LM = n * R-squared
p_value = 1 - chi2.cdf(LM, 1)                   # 1 regressor without the constant
print(LM)
print(p_value)

# Built-in tests: LM, p-value of LM, F, p-value of F
print(het_breuschpagan(model_ols.resid, X_d))
print(het_white(model_ols.resid, X_d))

# 5. Robust models, one by one
model_HC0 = sm.OLS(y_d, X_d).fit(cov_type="HC0", use_t=True)
print(model_HC0.summary())

model_HC1 = sm.OLS(y_d, X_d).fit(cov_type="HC1", use_t=True)
print(model_HC1.summary())

model_HC2 = sm.OLS(y_d, X_d).fit(cov_type="HC2", use_t=True)
print(model_HC2.summary())

model_HC3 = sm.OLS(y_d, X_d).fit(cov_type="HC3", use_t=True)
print(model_HC3.summary())

# 6. Table of standard errors
table = pd.DataFrame(index=["const", "x"])
table["OLS"] = model_ols.bse
table["HC0"] = model_HC0.bse
table["HC1"] = model_HC1.bse
table["HC2"] = model_HC2.bse
table["HC3"] = model_HC3.bse

# True standard errors: we know sigma because we created the data
XtX_inv = np.linalg.inv(X_d.T @ X_d)
V_true = XtX_inv @ X_d.T @ np.diag(sigma_d**2) @ X_d @ XtX_inv
table["True"] = np.sqrt(np.diag(V_true))
print(table.round(3))

### For our model
from statsmodels.stats.diagnostic import het_breuschpagan

y = df["lw"]
X = df[["iq", "s", "expr", "tenure", "rns", "smsa",
        "_Iyear_67", "_Iyear_68", "_Iyear_69",
        "_Iyear_70", "_Iyear_71", "_Iyear_73"]]
X = sm.add_constant(X)

# Base model: OLS
model1 = sm.OLS(y, X).fit()
print(model1.summary())

# Breusch-Pagan test: LM, p-value of LM, F, p-value of F
print(het_breuschpagan(model1.resid, X))

# Robust standard errors: change only cov_type
model1_HC0 = sm.OLS(y, X).fit(cov_type="HC0", use_t=True)
print(model1_HC0.summary())

model1_HC1 = sm.OLS(y, X).fit(cov_type="HC1", use_t=True)
print(model1_HC1.summary())

model1_HC2 = sm.OLS(y, X).fit(cov_type="HC2", use_t=True)
print(model1_HC2.summary())

model1_HC3 = sm.OLS(y, X).fit(cov_type="HC3", use_t=True)
print(model1_HC3.summary())

# Table of standard errors
table = pd.DataFrame()
table["OLS"] = model1.bse
table["HC0"] = model1_HC0.bse
table["HC1"] = model1_HC1.bse
table["HC2"] = model1_HC2.bse
table["HC3"] = model1_HC3.bse
print(table.round(5))
