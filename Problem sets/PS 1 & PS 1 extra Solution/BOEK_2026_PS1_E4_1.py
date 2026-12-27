# -*- coding: utf-8 -*-
"""
BOEK 2026 - Problem Set 1 - Exercise E4.1 Growth and Trade (data: Growth)

How to run it in Spyder:
  - Each block that starts with "# %%" is a CELL.
  - Click inside a cell and press Ctrl+Enter to run only that cell.
  - Run the cells in order, from the first to the last.
  - Everything after a "#" is a comment for you. Python ignores it.
"""

# %% Step 1: load the tools (packages) we need
# pandas      : works with data tables ("DataFrames")
# numpy       : vectors, matrices and matrix algebra (we use it to check the
#               OLS formula from the lecture)
# matplotlib  : draws plots
# statsmodels : runs regressions
# "import ... as ..." gives each package a short nickname, e.g. pd for pandas.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# %% Step 2: tell Python where the data file is
# CHANGE this line to the folder on YOUR computer where Growth.xlsx is saved.
# The r in front of the quotes ("raw string") lets us write Windows paths
# with backslashes \ without problems.

folder = r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Ready to teach\RTA_Problem_set\Problem set 1\PS1_data"

file_path = folder + "\\" + "Growth.xlsx"
print(file_path)


# %% Step 3: read the data
# The first row of Growth.xlsx already contains the variable names, so
# pandas reads them automatically. We do NOT type the names ourselves:
# a typo, or a different order of the columns, would silently give a
# variable the wrong name.
# The data set has no missing values, so no extra options are needed.

data = pd.read_excel(file_path)

# Write all variable names in lower case, so that "Country_name" and
# "country_name" are the same for us.
data.columns = data.columns.str.lower()

# Always look at the data before using it.
print(data.columns.tolist())   # the variable names
print(data.shape)              # (number of rows, number of columns): 65 countries
print(data.head())             # the first 5 rows


# =============================================================================
# E4.1 a. Scatterplot of Growth on TradeShare
# =============================================================================

# %% Step 4: scatterplot
# "Growth ON TradeShare" means Y = growth (vertical axis) and
# X = tradeshare (horizontal axis).
# plt.subplots() creates an empty figure; figsize = (width, height) in inches.
# ax.scatter(x, y) draws one dot per country; s=20 is the size of the dots.

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(data["tradeshare"], data["growth"], s=20)
ax.set_xlabel("TradeShare (average share of trade in GDP)")
ax.set_ylabel("Growth (average annual % growth, 1960-1995)")
ax.set_title("E4.1 (a): Growth on TradeShare, 65 countries")
plt.show()     # in Spyder the figure appears in the "Plots" pane

# The correlation summarizes the linear relationship in one number (-1 to 1).
# round(x, 3) keeps 3 decimals.
print("Correlation(growth, tradeshare) =",
      round(data["growth"].corr(data["tradeshare"]), 3))


# =============================================================================
# E4.1 b. Find Malta
# =============================================================================

# %% Step 5: locate Malta
# data["country_name"] == "Malta" compares every name with "Malta" and gives
# a column of True/False values: True only in Malta's row.
# Note: "==" TESTS equality; a single "=" would ASSIGN a value.

malta = data["country_name"] == "Malta"

# .loc[rows, columns] selects part of the table.
print(data.loc[malta, ["country_name", "tradeshare", "growth"]])

# The symbol ~ means NOT: ~malta is True for every country except Malta.
print("Largest TradeShare of the other countries:",
      round(data.loc[~malta, "tradeshare"].max(), 3))

# Same scatterplot, with Malta drawn in red.
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(data.loc[~malta, "tradeshare"], data.loc[~malta, "growth"], s=20)
ax.scatter(data.loc[malta, "tradeshare"], data.loc[malta, "growth"],
           s=60, color="red", label="Malta")
ax.set_xlabel("TradeShare")
ax.set_ylabel("Growth (%)")
ax.set_title("E4.1 (b): Malta on the scatterplot")
ax.legend()    # shows the label "Malta"
plt.show()


# =============================================================================
# E4.1 c. Regression with all observations
# =============================================================================

# %% Step 6: OLS regression of growth on tradeshare
# smf.ols("y ~ x", data=data) sets up the model
#       growth_t = beta_1 + beta_2 * tradeshare_t + epsilon_t
# The constant beta_1 is added AUTOMATICALLY.
# .fit() computes the OLS estimates.

model_all = smf.ols("growth ~ tradeshare", data=data).fit()

# The full regression table. For now, look at the column "coef":
#   row "Intercept"  = estimated constant  (beta_1 hat)
#   row "tradeshare" = estimated slope     (beta_2 hat)
print(model_all.summary())

# .params holds the estimates; we take them out by name.
b1_all = model_all.params["Intercept"]
b2_all = model_all.params["tradeshare"]
print(f"Intercept = {b1_all:.3f}, slope = {b2_all:.3f}")   # :.3f = 3 decimals

# Prediction: .predict() needs a table with the SAME variable name as in the
# regression. It computes beta_1 hat + beta_2 hat * tradeshare.
new = pd.DataFrame({"tradeshare": [0.5, 1.0]})
print("Predicted growth at tradeshare = 0.5 and 1.0:",
      model_all.predict(new).round(3).tolist())

# %% Step 7: check with the matrix formula from the lecture
#       beta_hat = (X'X)^(-1) X'y
# np.ones(n)        : a column of n ones (the constant)
# np.column_stack() : puts the columns side by side -> the n x 2 matrix X
# .to_numpy()       : turns a pandas column into a numpy vector
# X.T               : the transpose X'
# @                 : matrix multiplication
# np.linalg.inv()   : the inverse of a matrix

X = np.column_stack([np.ones(len(data)), data["tradeshare"]])
y = data["growth"].to_numpy()
beta_hat = np.linalg.inv(X.T @ X) @ X.T @ y
print("(X'X)^(-1) X'y =", beta_hat.round(3))   # the same numbers as in Step 6


# =============================================================================
# E4.1 d. Regression without Malta
# =============================================================================

# %% Step 8: drop Malta and run the regression again
# data.loc[~malta] keeps all rows except Malta's: 64 countries.

data_no_malta = data.loc[~malta]
model_nm = smf.ols("growth ~ tradeshare", data=data_no_malta).fit()
print(model_nm.summary())

b1_nm = model_nm.params["Intercept"]
b2_nm = model_nm.params["tradeshare"]
print(f"Without Malta: intercept = {b1_nm:.3f}, slope = {b2_nm:.3f}")
print("Predicted growth at tradeshare = 0.5 and 1.0:",
      model_nm.predict(new).round(3).tolist())


# =============================================================================
# E4.1 e. Plot both regression lines
# =============================================================================

# %% Step 9: both fitted lines on the scatterplot
# To draw a line we compute it on many x values:
# np.linspace(start, stop, 100) gives 100 equally spaced numbers.
# ax.plot(x, y) joins the points; "--" draws a dashed line.

grid = np.linspace(0, data["tradeshare"].max() * 1.05, 100)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(data.loc[~malta, "tradeshare"], data.loc[~malta, "growth"], s=20)
ax.scatter(data.loc[malta, "tradeshare"], data.loc[malta, "growth"],
           s=60, color="red", label="Malta")
ax.plot(grid, b1_all + b2_all * grid, label=f"With Malta: slope {b2_all:.2f}")
ax.plot(grid, b1_nm + b2_nm * grid, "--", label=f"Without Malta: slope {b2_nm:.2f}")
ax.set_xlabel("TradeShare")
ax.set_ylabel("Growth (%)")
ax.set_title("E4.1 (e): Fitted regression lines")
ax.legend()
plt.show()

# Why is the line with Malta steeper? Malta lies far to the right of the
# average tradeshare AND has a high growth rate. OLS minimizes the sum of
# SQUARED residuals, so a point far from the mean of X pulls the line
# strongly towards itself.
print("Mean tradeshare:", round(data["tradeshare"].mean(), 3),
      "| Malta:", round(data.loc[malta, "tradeshare"].iloc[0], 3))


# =============================================================================
# E4.1 f. Discussion question: no computation needed
# =============================================================================
# Hint: find out where Malta is and what kind of trade it does (for example,
# goods that only pass through its ports). Does Malta belong in the same
# population as the other 64 countries?
