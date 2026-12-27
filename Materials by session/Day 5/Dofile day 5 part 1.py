import os 
import sys
# Add the directory to sys.path
sys.path.append(r'D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Software Instructions')
# Set working directory
os.chdir(r'D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Materials by session\Day 5')
import statsmodels.api as sm
import pandas as pd
from boek_reg import boekols
#Practice: We are now studying the first dataset used in regression analysis
#The GaltonFamilies file
"""
1. Import this file to python
2. Explore each variable using the following command: .describe(), .mean(),
    .median(), .mode(), .std(), .var(), .sum(), .min() and .max()
3. Graph the kernel density, the historgram and the box plot of each variable.
4. Run a regrssion model explaining the variation of Height on "father" and "mother"
"""
file_path = r'GaltonFamilies.xlsx'
df_galton = pd.read_excel(file_path, sheet_name='GaltonFamilies', header = None)

"""
missing optional dependency 'openpyxl'.  Use pip or conda to install openpyxl.
pip install openpyxl
"""
# Assign new column names
df_galton.columns = ['id', 'family', 'father', 'mother', 'midparentHeight', 'children', 'childNum', 'gender', 'Height']
X = df_galton[['father', 'mother', 'children', 'childNum']].dropna()
y = df_galton[['Height']] 
# Optional: Display the first few rows to verify the changes
print(df_galton.head())

from boek_tab import tab 
tab(df_galton, 'childNum') 

tab(df_galton, 'gender') 

boekols(y, X)

##demonstrating the FWL theorem

X_1 = df_galton[['father', 'mother']].dropna()
X_2 = df_galton[['children', 'childNum']].dropna()

model_y = boekols(y, X_1)
y_tilde = model_y.resid.dropna() 

model_X_2_1 = boekols(df_galton['children'], X_1)
X_2_1_tilde = model_X_2_1.resid 

model_X_2_2 = boekols(df_galton['childNum'], X_1)
X_2_2_tilde = model_X_2_2.resid 

X_2_tilde = pd.concat([X_2_1_tilde, X_2_2_tilde], axis=1)

# Convert to DataFrame with proper names
X_tilde = pd.DataFrame({
    "X_2_1_tilde": X_2_1_tilde,
    "X_2_2_tilde": X_2_2_tilde
})
# Fit model
model = sm.OLS(y_tilde, X_tilde).fit()

print(model.summary())

##Applying the FWL 

X_1 = df_galton[['father', 'mother', 'children', 'childNum']].dropna()
y_1 = df_galton[['Height']] 

#without a constant

model = sm.OLS(y_1, X_1).fit()
print(model.summary())

##consequence of no constant term

# Residuals and fitted values
resid_nocons = model.resid
fitted_nocons = model.fittedvalues
y = y_1['Height']   # ensure it's a Series, not DataFrame

# --- 1. Means ---
mean_y = y.mean()
mean_fitted = fitted_nocons.mean()

print("Mean of y:", mean_y)
print("Mean of fitted (no constant):", mean_fitted)

# --- 2. Sum of residuals ---
sum_resid = resid_nocons.sum()
print("Sum of residuals:", sum_resid)

##computing the R-squared 
import numpy as np

# --- 3. Correlation method ---
corr = np.corrcoef(y, fitted_nocons)
print(corr) 
corr = corr[0,1] 
R2_corr = corr**2
print("R^2 via correlation^2:", R2_corr)

# --- 4. Variation explained (fitted / total) ---
total_var = ((y - mean_y)**2).sum()           # total variation
explained_var = ((fitted_nocons - mean_y)**2).sum() 
R2_var = explained_var / total_var
print("R^2 via explained/total:", R2_var)

# --- 5. Residual method (1 - SSR/SST) ---
SSR = (resid_nocons**2).sum()                 # sum of squared residuals
R2_resid = 1 - SSR / total_var
print("R^2 via 1 - SSR/SST:", R2_resid)


##With a constant

# === With a constant ===
X_1c = sm.add_constant(X_1)        # add intercept
model_c = sm.OLS(y_1, X_1c).fit()
print(model_c.summary())

# Residuals and fitted values
resid_cons = model_c.resid
fitted_cons = model_c.fittedvalues
y = y_1['Height']

# --- 1. Means ---
mean_y = y.mean()
mean_fitted_c = fitted_cons.mean()
print("Mean of y:", mean_y)
print("Mean of fitted (with constant):", mean_fitted_c)

# --- 2. Sum of residuals ---
sum_resid_c = resid_cons.sum()
print("Sum of residuals (with constant):", sum_resid_c)

# --- 3. Correlation method ---
corr_c = np.corrcoef(y, fitted_cons)[0,1]
R2_corr_c = corr_c**2
print("R^2 via correlation^2:", R2_corr_c)

# --- 4. Variation explained (fitted / total) ---
total_var = ((y - mean_y)**2).sum()                   # total variation around mean
explained_var_c = ((fitted_cons - mean_y)**2).sum()
R2_var_c = explained_var_c / total_var
print("R^2 via explained/total:", R2_var_c)

# --- 5. Residual method (1 - SSR/SST) ---
SSR_c = (resid_cons**2).sum()
R2_resid_c = 1 - SSR_c / total_var
print("R^2 via 1 - SSR/SST:", R2_resid_c)

### When no constant is needed?

# Father
X_const = sm.add_constant(pd.Series(1, index=X_1.index))
model_father = sm.OLS(X_1['father'], X_const).fit()
resid_father = model_father.resid
print(model_father.summary())
# Mother
model_mother = sm.OLS(X_1['mother'], X_const).fit()
resid_mother = model_mother.resid

# Children
model_children = sm.OLS(X_1['children'], X_const).fit()
resid_children = model_children.resid

# ChildNum
model_childNum = sm.OLS(X_1['childNum'], X_const).fit()
resid_childNum = model_childNum.resid

# Height (y_1)
model_height = sm.OLS(y_1['Height'], X_const).fit()
resid_height = model_height.resid

#Combine the residuals into one dataframe

residuals = pd.DataFrame({
    "resid_father": resid_father,
    "resid_mother": resid_mother,
    "resid_children": resid_children,
    "resid_childNum": resid_childNum,
    "resid_height": resid_height
})

# Define dependent and independent variables
y_demeaned = residuals['resid_height']
X_demeaned = residuals[['resid_father', 'resid_mother', 'resid_children', 'resid_childNum']]

# --- With constant ---
X_demeaned_const = sm.add_constant(X_demeaned)
model_with_const = sm.OLS(y_demeaned, X_demeaned_const).fit()
print("=== Regression with constant ===")
print(model_with_const.summary())

# --- Without constant ---
X_demeaned = residuals[['resid_father', 'resid_mother', 'resid_children', 'resid_childNum']]

model_no_const = sm.OLS(y_demeaned, X_demeaned).fit()
print("\n=== Regression without constant ===")
print(model_no_const.summary())

# --- Original model  ---
X = sm.add_constant(X)
model_orig = sm.OLS(y, X).fit()
print("\n=== Full Regression model===")
print(model_orig.summary())

'''
Jane Monet Painting problem
pip install --upgrade --force-reinstall zstandard
'''
monet = r'D:\OneDrive\Teaching\VGU\BOEK\BOEK2026\Sent_to_students\Materials by session\Day 5\JaneMonet.csv'
df_monet = pd.read_csv(monet)
df_monet['HEIGHT_times_WIDTH'] = df_monet['HEIGHT']*df_monet['WIDTH']
df_monet['HEIGHT_to_WIDTH'] = df_monet['WIDTH']/df_monet['HEIGHT']
df_monet['ONES'] = 1

##model 1
df_monet['log_width'] = np.log(df_monet['WIDTH'])
df_monet['log_height'] = np.log(df_monet['HEIGHT'])

model1  = boekols(df_monet['PRICE'], df_monet[['ONES','log_width','log_height']])


##model 2 


df_monet['log_h_times_w'] = np.log(df_monet['HEIGHT_times_WIDTH'])
df_monet['log_h_to_w'] = np.log(df_monet['HEIGHT_to_WIDTH'])

model2  = boekols(df_monet['PRICE'], df_monet[['ONES','log_h_times_w','log_h_to_w']])


## Comparing
P = np.array([
    [1, 0, 0],
    [0, 1, 1],
    [0, 1, -1]
])

print("P =\n", P)


P_inv = np.linalg.inv(P)
print("P inverse =\n", P_inv)



#Results

# Example: extract params (as vectors)
beta_hat_1 = model1.params.values.reshape(-1,1)   # column vector
beta_hat_2 = model2.params.values.reshape(-1,1)

# Apply transformation
beta_hat_3  = P_inv @ beta_hat_1

# Put into one DataFrame
result = pd.DataFrame(
    np.hstack([beta_hat_1, beta_hat_2, beta_hat_3]),
    columns=["model1", "model2", "P_inv * model1"]
)

print(result)
