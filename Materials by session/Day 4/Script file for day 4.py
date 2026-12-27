import pandas as pd
import statsmodels.formula.api as smf


file_path = r"D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Ready to teach\Day 4\Data\GaltonFamilies.xlsx"
galton = pd.read_excel(file_path, header=None)

print(galton.head())

galton.columns = ["Order", "Family", "Father", "Mother", "Mid-parent", "Kids", "ordered_height", "Gender", "Height"]

print(galton.head())



model = smf.ols("Height ~ Father + Mother + Kids + C(Gender)", data=galton).fit()
print(model.summary())


model = smf.ols("Height ~ Father + Mother ", data=galton).fit()
print(model.summary())


model = smf.ols("Height ~ Father + Kids + C(Gender)", data=galton).fit()
print(model.summary())


import numpy as np
"""
We are interested in the relationship between Father and Height only. 
However, we still need to control for other factors. The FWL theorem explains
the meaning of controlling for other variables
""" 
model = smf.ols("Height ~ Father + Mother + Kids + C(Gender)", data=galton).fit()
print(model.summary())

# Use the same complete observations for every variable
data = galton[["Height", "Father", "Mother", "Kids", "Gender"]].dropna()

# Define the dependent variable and the regressor of interest as column vectors
y = data[["Height"]].to_numpy(dtype=float)
x1 = data[["Father"]].to_numpy(dtype=float)

# Define each control explicitly
n = len(data)
constant = np.ones(n)
mother = data["Mother"].to_numpy(dtype=float)
kids = data["Kids"].to_numpy(dtype=float)

# Accept either M/F or male/female labels
gender = data["Gender"].astype(str).str.strip().str.lower()
male = gender.map({"m": 1, "male": 1, "f": 0, "female": 0})

X2 = np.column_stack((constant, mother, kids, male.to_numpy(dtype=float)))

# Construct P_Z = Z(Z'Z)^(-1)Z' and M_Z = I - P_Z
P_X2 = X2 @ np.linalg.solve(X2.T @ X2, X2.T)
M_X2 = np.eye(n) - P_X2

# Remove the contribution of the controls from both Height and Father
y_tilde = M_X2 @ y
x1_tilde = M_X2 @ x1

# FWL slope: (x_tilde' y_tilde) / (x_tilde' x_tilde)
beta_fwl = (x1_tilde.T @ y_tilde).item() / (x1_tilde.T @ x1_tilde).item()

# Compare with the full OLS regression
print(f"Father coefficient from FWL:      {beta_fwl:.8f}")
print(f"Father coefficient from full OLS: {model.params['Father']:.8f}")