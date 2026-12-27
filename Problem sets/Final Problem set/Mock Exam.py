import os
import sys
# Add the directory to sys.path
sys.path.append(r'D:\OneDrive\Teaching\VGU\BOEK\2024')
sys.path.append(r'D:\OneDrive\Teaching\VGU\BOEK\2024\Data Wooldridge')

# Set working directory
os.chdir(r'D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 5')
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import numpy as np 
import seaborn as sns

from boek_reg import boekols
from boek_sum import summarize
from boek_tab import tab 
from boek_sumd import sumd


mock_exam =pd.read_excel(r'D:\OneDrive\Teaching\VGU\BOEK\2024\30 questions\birthweight_smoking.xlsx')
mock_exam['birthweight'] = mock_exam['birthweight']/1000
model = boekols(mock_exam[['birthweight']], mock_exam[['nprevist', 'alcohol', 'smoker']])

cov_matrix          = model.cov_params()
print(cov_matrix)
from scipy.stats import t


X = mock_exam[['nprevist', 'alcohol', 'smoker']]
X = sm.add_constant(X)  # Add constant for the intercept
y = mock_exam['birthweight']

model = sm.OLS(y, X).fit()

from statsmodels.stats.diagnostic import het_breuschpagan
# Perform Breusch-Pagan test for heteroskedasticity
bp_test = het_breuschpagan(model.resid, X)
bp_stat = bp_test[0]  # Breusch-Pagan test statistic
bp_p_value = bp_test[1]  # p-value for the test

print("\nBreusch-Pagan Test:")
print(f"Test Statistic: {bp_stat}")
print(f"p-value: {bp_p_value}")


# Step 2: Perform the Breusch-Godfrey Test
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
nlags = 2  # Specify the number of lags (e.g., AR(2))
bg_test = acorr_breusch_godfrey(model, nlags=nlags)

# Extract results
lm_stat = bg_test[0]  # LM statistic
p_value = bg_test[1]  # p-value

# Print results
print("Breusch-Godfrey Test Results:")
print(f"LM Statistic: {lm_stat}")
print(f"p-value: {p_value}")


# Step 2: Compute predicted values and add higher-order terms
mock_exam['y_hat'] = model.fittedvalues
mock_exam['y_hat_squared'] = mock_exam['y_hat'] ** 2
mock_exam['y_hat_cubed'] = mock_exam['y_hat'] ** 3

# Step 3: Fit the auxiliary regression (including higher-order terms)
X_aux = mock_exam[['nprevist', 'alcohol', 'smoker', 'y_hat_squared', 'y_hat_cubed']]
X_aux = sm.add_constant(X_aux)  # Add intercept
aux_model = sm.OLS(y, X_aux).fit()

# Step 4: Perform the F-test
f_test = aux_model.compare_f_test(model)

# Display the results
print("Ramsey RESET Test Results:")
print(f"F-statistic: {f_test[0]}")
print(f"p-value: {f_test[1]}")


from statsmodels.stats.outliers_influence import variance_inflation_factor

# Function to compute VIF for a given DataFrame of explanatory variables
def compute_vif(X):
    vif_data = pd.DataFrame()
    vif_data['Variable'] = X.columns
    vif_data['VIF'] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif_data

# Compute VIF for the explanatory variables in the model
vif_results = compute_vif(X)

# Display the VIF results
print(vif_results)




