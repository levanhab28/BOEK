import numpy as np
import pandas as pd
import statsmodels.api as sm
 
 
# -----------------------------------------------------------------------------
# Step 0. Load the data
# (The book calls it Table F2.2; our file is named TableF2-1.csv.)
# -----------------------------------------------------------------------------
path = r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Materials by session\Day 5\TableF2-1.csv"
data = pd.read_csv(path)
 
print(data.head())          # look at the first rows
print(data.columns)         # check the column names
print("Number of observations:", len(data))
 
 
# -----------------------------------------------------------------------------
# Step 1. Build the variables one at a time
#   G      = quantity of gasoline = expenditure / price  (GASEXP / GASP)
#   pop    = population
#   Income = total disposable income
# -----------------------------------------------------------------------------
G = data["GASEXP"] / data["GASP"]
 
ln_G_pop      = np.log(G / data["POP"])                 # dependent variable
ln_Income_pop = np.log(data["INCOME"] / data["POP"])    # income per capita
ln_PG         = np.log(data["GASP"])                    # price of gasoline
ln_Pnewcars   = np.log(data["PNC"])                     # price of new cars
ln_Pusedcars  = np.log(data["PUC"])                     # price of used cars
 
 
# -----------------------------------------------------------------------------
# Step 2. Define y (an n x 1 vector)
# -----------------------------------------------------------------------------
y = ln_G_pop.to_numpy()
n = len(y)
print("y has shape:", y.shape)
 
 
# -----------------------------------------------------------------------------
# Step 3. Build the X matrix step by step
# -----------------------------------------------------------------------------
# 3a. The constant: a column of ones
const = np.ones(n)
 
# 3b. Each regressor as a numpy vector
x2 = ln_Income_pop.to_numpy()
x3 = ln_PG.to_numpy()
x4 = ln_Pnewcars.to_numpy()
x5 = ln_Pusedcars.to_numpy()
 
# 3c. Stack the columns side by side: X is n x K
X = np.column_stack([const, x2, x3, x4, x5])
K = X.shape[1]
print("X has shape:", X.shape)      # should be (52, 5)
print(X[:5, :])                     # first 5 rows of X
 
 
# =============================================================================
# PART 1: OLS BY HAND
# =============================================================================
 
# Step 4. X'X  (K x K matrix)
XtX = X.T @ X
print("\nX'X =\n", XtX)
 
# Step 5. (X'X)^(-1)
XtX_inv = np.linalg.inv(XtX)
print("\n(X'X)^(-1) =\n", XtX_inv)
 
# Step 6. X'y  (K x 1 vector)
Xty = X.T @ y
print("\nX'y =\n", Xty)
 
# Step 7. b = (X'X)^(-1) X'y
b = XtX_inv @ Xty
print("\nb (by hand) =\n", b)
 
# Step 8. Residuals: e = y - Xb
e = y - X @ b
 
# Step 9. s^2 = e'e / (n - K)
s2 = (e @ e) / (n - K)
print("\ns^2 =", s2)
 
# Step 10. Var(b) = s^2 (X'X)^(-1), standard errors = sqrt of the diagonal
Var_b = s2 * XtX_inv
se = np.sqrt(np.diag(Var_b))
 
# Step 11. t statistics = b / se
t = b / se
 
# Step 12. R-squared = 1 - e'e / sum of (y - ybar)^2
ybar = np.mean(y)
R2 = 1 - (e @ e) / np.sum((y - ybar) ** 2)
 
# Step 13. Show the results in a small table
names = ["Constant", "ln(Income/pop)", "ln PG", "ln Pnewcars", "ln Pusedcars"]
results_by_hand = pd.DataFrame({"b": b, "std. error": se, "t": t}, index=names)
print("\n----- OLS by hand -----")
print(results_by_hand)
print("R-squared:", R2)
 
 
# =============================================================================
# PART 2: OLS WITH STATSMODELS
# =============================================================================
 
# Step 14. statsmodels needs the same y and X (X already has the constant)
model = sm.OLS(y, X)
results = model.fit()
print("\n----- statsmodels -----")
print(results.summary(xname=names, yname="ln(G/pop)"))
 
 
# Step 15. Compare the two sets of results
comparison = pd.DataFrame({
    "b (by hand)": b,
    "b (statsmodels)": results.params,
    "se (by hand)": se,
    "se (statsmodels)": results.bse,
}, index=names)
print("\n----- Comparison -----")
print(comparison)
print("Same coefficients?", np.allclose(b, results.params))
print("Same std. errors? ", np.allclose(se, results.bse))