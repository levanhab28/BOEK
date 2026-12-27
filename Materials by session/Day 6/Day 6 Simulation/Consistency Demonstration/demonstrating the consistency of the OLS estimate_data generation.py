import numpy as np
import pandas as pd
import statsmodels.api as sm
import os

# Set the current directory
os.chdir(r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Consistency Demonstration")


# Set random seed for reproducibility
np.random.seed(5000)

# Simulate 2,000,000 observations
n = 2000000
epsilon = np.random.normal(0, 1, n)
x_2 = np.random.chisquare(df=4, size=n)
const = np.ones(n)
y = 4 * const + 3 * x_2 + epsilon

# Store the data in a DataFrame
df_full = pd.DataFrame({
    'y': y,
    'x_2': x_2,
    'const': const
})



# Save simulated data (equivalent to 'save simulation.dta')
df_full.to_csv('simulation.csv', index=False)


# Create an empty DataFrame with 5000 rows and columns for each sample size
sample_sizes = [100, 200, 500, 1000, 5000, 10000, 20000, 40000, 60000, 80000, 
                100000, 200000, 300000, 400000, 500000, 600000, 700000, 800000, 
                900000, 1000000]
df_small = pd.DataFrame(np.zeros((5000, len(sample_sizes))), columns=sample_sizes)


# Load the full dataset
df_full = pd.read_csv('simulation.csv')

# Loop through sample sizes and store OLS coefficient for each size
for size in [100, 200, 500, 1000, 5000, 10000, 20000, 40000, 60000, 80000, 
                100000, 200000, 300000, 400000, 500000, 600000, 700000, 800000, 900000, 1000000]:
    for j in range(5000):
        # Sample 'size' observations
        sample_df = df_full.sample(n=size)
        
        # Perform OLS regression without constant (equivalent to Stata's 'nocons')
        X = sm.add_constant(sample_df['x_2'], prepend=False)  # Add constant
        model = sm.OLS(sample_df['y'], X).fit()
        
        # Store the coefficient of x_2 in the corresponding column and row
        df_small.loc[j, size] = model.params['x_2']

# Save the results to CSV (equivalent to 'save ols_consistency, replace')
df_small.to_csv('ols_consistency.csv', index=False)
df_small.to_stata('consistency_demonstration.dta', index=False)
