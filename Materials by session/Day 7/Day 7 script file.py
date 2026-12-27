import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

# Load the data
data = pd.read_excel(r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Ready to teach\Day 7\GaltonFamilies.xlsx", header=None)
data.columns = ["row", "family", "father", "mother", "midparentHeight",
                "children", "childNum", "gender", "childHeight"]
data = data.drop(columns="childNum")
data["male"] = (data["gender"] == "male").astype(int)

# Run the regression (the constant is added automatically)
model = smf.ols("childHeight ~ father + mother + male", data=data).fit()
print(model.summary())

# Variance-covariance matrix (manual Step 4)
print(model.cov_params())

# t-test of H0: father = mother (manual Step 9)
print(model.t_test("father = mother"))

# F-test of H0: father = mother = male = 0 (manual Step 10)
print(model.f_test("father = 0, mother = 0, male = 0"))

# Step 0. Load the data (the file has no row of variable names), then drop childNum
data = pd.read_excel(r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Ready to teach\Day 7\GaltonFamilies.xlsx", header=None)
data.columns = ["row", "family", "father", "mother", "midparentHeight",
                "children", "childNum", "gender", "childHeight"]
data = data.drop(columns="childNum")
print(data.head())

# Step 1. Build y and X:  childHeight = b1 + b2 father + b3 mother + b4 male + e
y = data["childHeight"].to_numpy()
const = np.ones(len(y))
father = data["father"].to_numpy()
mother = data["mother"].to_numpy()
male = (data["gender"] == "male").to_numpy().astype(float)
X = np.column_stack([const, father, mother, male])
n = X.shape[0]
K = X.shape[1]
print("n =", n, " K =", K)

# Step 2. OLS estimates:  b = (X'X)^(-1) X'y
XtX = X.T @ X
Xty = X.T @ y
XtX_inv = np.linalg.inv(XtX)
beta_hat  = XtX_inv @ Xty
print("Beta hat =", beta_hat)

# Step 3. Residuals and s2 = e'e / (n - K)
epsilon_hat = y - X @ beta_hat
RSS = epsilon_hat @ epsilon_hat
df = n - K
sigma_hat_sq  = RSS / df
print("RSS =", RSS, " Sigma hat squared  =", sigma_hat_sq)

# Step 4. Variance-covariance matrix:  s2 (X'X)^(-1)
V =  sigma_hat_sq* XtX_inv
print("Var-cov matrix:\n", V)

# Step 5. Standard errors = square roots of the diagonal
se = np.sqrt(np.diag(V))
print("se =", se)

# Step 6. t-statistics for H0: beta_j = 0
t = beta_hat / se
print("t =", t)

# Step 7. Two-sided p-values:  2 * P(T > |t|)
p_t = 2 * (1 - stats.t.cdf(np.abs(t), df))
print("p-values =", p_t)

# Step 8. Critical value of t from alpha (two-sided)
alpha = 0.05
t_crit = stats.t.ppf(1 - alpha / 2, df)
print("t critical =", t_crit)
print("Reject H0?", np.abs(t) > t_crit)

# Step 9. t-test of H0: beta_father = beta_mother
# Var(b2 - b3) = Var(b2) + Var(b3) - 2 Cov(b2, b3)
diff = beta_hat[1] - beta_hat[2]
se_diff = np.sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2])
t_diff = diff / se_diff
p_diff = 2 * (1 - stats.t.cdf(np.abs(t_diff), df))
print("t (father = mother) =", t_diff, " p =", p_diff)

# Step 10. F-test of H0: beta_father = beta_mother = beta_male = 0
# F = (Rb - r)' [R V R']^(-1) (Rb - r) / q
R = np.array([[0, 1, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])
r = np.array([0, 0, 0])
q = R.shape[0]
d = R @ beta_hat - r
F = d @ np.linalg.inv(R @ V @ R.T) @ d / q
print("F =", F)

# Step 11. The same F from the sums of squares
TSS = np.sum((y - y.mean()) ** 2)
R2 = 1 - RSS / TSS
F_check = ((TSS - RSS) / q) / (RSS / df)
print("R2 =", R2, " F from RSS =", F_check)

# Step 12. p-value and critical value of F (right tail only)
p_F = 1 - stats.f.cdf(F, q, df)
F_crit = stats.f.ppf(1 - alpha, q, df)
print("p-value of F =", p_F)
print("F critical =", F_crit)
print("Reject H0?", F > F_crit)


















