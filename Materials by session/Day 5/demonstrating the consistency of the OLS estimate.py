import numpy as np
import pandas as pd
import statsmodels.api as sm
import os

# Set the current directory
os.chdir(r"D:\OneDrive\Teaching\VGU\BOEK\2025\Day 7")


# Set random seed for reproducibility
np.random.seed(555555)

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
                100000, 200000, 300000, 400000, 500000, 600000, 700000, 800000,
                900000, 1000000]:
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



##Graphing 

df_small = pd.read_csv('ols_consistency - 1.csv')

import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import numpy as np


# Set the true parameter value
true_value = 3

# Assuming df_small is your dataframe containing the columns 'b_100', 'b_200', 'b_500', 'b_1000'
# Calculate min and max values for each variable
min_b100 = df_small['b_100'].min()
max_b100 = df_small['b_100'].max()

min_b200 = df_small['b_200'].min()
max_b200 = df_small['b_200'].max()

min_b500 = df_small['b_500'].min()
max_b500 = df_small['b_500'].max()

min_b1000 = df_small['b_1000'].min()
max_b1000 = df_small['b_1000'].max()

# Create the kernel density plot
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(['b_100', 'b_200', 'b_500', 'b_1000'], ['n = 100', 'n = 200', 'n = 500', 'n = 1000']):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(2.85, 3.15, 1000)
        plt.plot(x_vals, kde(x_vals), label=label)
    
    # Add a vertical line at the true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {true_value}")
    
    # Set axis limits
    plt.xlim(2.85, 3.15)
    plt.ylim(y_limits)
    
    # Add y-axis labels and turn off x-axis title
    plt.ylabel(y_label)
    plt.xlabel("")

    # Add x-axis labels with min/max values
    plt.xticks([2.85, 3.15, min_b100, max_b100, min_b200, max_b200, min_b500, max_b500, min_b1000, max_b1000],
               ['2.85', '3.15', f'{min_b100:.6f}', f'{max_b100:.6f}', f'{min_b200:.6f}', f'{max_b200:.6f}', 
                f'{min_b500:.6f}', f'{max_b500:.6f}', f'{min_b1000:.6f}', f'{max_b1000:.6f}'],
               rotation=45, fontsize='x-small')
    
    # Add legend in one row with 4 columns
    plt.legend(fontsize='small', ncol=5 , loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(true_value=true_value, y_label="Density", y_limits=(0, 40), file_name="kdensity_plot_100_1000.png")



# Set the true parameter value
true_value = 3

# Calculate min and max values for each variable
min_b1000 = df_small['b_1000'].min()
max_b1000 = df_small['b_1000'].max()

min_b5000 = df_small['b_5000'].min()
max_b5000 = df_small['b_5000'].max()

min_b10000 = df_small['b_10000'].min()
max_b10000 = df_small['b_10000'].max()

min_b20000 = df_small['b_20000'].min()
max_b20000 = df_small['b_20000'].max()

# Create the kernel density plot
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(['b_1000', 'b_5000', 'b_10000', 'b_20000'],
                          ['n = 1000', 'n = 5000', 'n = 10000', 'n = 20000']):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(2.95, 3.05, 1000)
        plt.plot(x_vals, kde(x_vals), label=label)
    
    # Add a vertical line at the true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {true_value}")
    
    # Set axis limits
    plt.xlim(2.95, 3.05)
    plt.ylim(y_limits)
    
    # Add y-axis labels and turn off x-axis title
    plt.ylabel(y_label)
    plt.xlabel("")

    # Add x-axis labels with min/max values
    plt.xticks([2.85, 3.15, min_b1000, max_b1000, min_b5000, max_b5000, min_b10000, max_b10000, min_b20000, max_b20000],
               ['2.85', '3.15', f'{min_b1000:.6f}', f'{max_b1000:.6f}', f'{min_b5000:.6f}', f'{max_b5000:.6f}', 
                f'{min_b10000:.6f}', f'{max_b10000:.6f}', f'{min_b20000:.6f}', f'{max_b20000:.6f}'],
               rotation=45, fontsize='x-small')
    
    # Add legend in one row with 4 columns
    plt.legend(fontsize='small', ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)

    # Add legend in one row with 4 columns
    plt.legend(fontsize='small', ncol=6 , loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(true_value=true_value, y_label="Density",
                          y_limits=(0, 200), file_name="kdensity_plot_1000_20000.png")

 


# Set the true parameter value
true_value = 3

# Calculate min and max values for each variable
min_b10000 = df_small['b_10000'].min()
max_b10000 = df_small['b_10000'].max()

min_b20000 = df_small['b_20000'].min()
max_b20000 = df_small['b_20000'].max()

min_b40000 = df_small['b_40000'].min()
max_b40000 = df_small['b_40000'].max()

min_b60000 = df_small['b_60000'].min()
max_b60000 = df_small['b_60000'].max()

min_b80000 = df_small['b_80000'].min()
max_b80000 = df_small['b_80000'].max()

min_b100000 = df_small['b_100000'].min()
max_b100000 = df_small['b_100000'].max()

# Create the kernel density plot
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(
        ['b_10000', 'b_20000', 'b_40000', 'b_60000', 'b_80000', 'b_100000'],
        ['n = 10000', 'n = 20000', 'n = 40000', 'n = 60000', 'n = 80000', 'n = 100000']
    ):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(2.85, 3.15, 1000)
        plt.plot(x_vals, kde(x_vals), label=label)
    
    # Add a vertical line at the true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {true_value}")
    
    # Set axis limits
    plt.xlim(2.85, 3.15)
    plt.ylim(y_limits)
    
    # Add y-axis label and remove x-axis label
    plt.ylabel(y_label)
    plt.xlabel("")

    # Add x-axis labels with min/max values
    plt.xticks(
        [2.85, 3.15, min_b10000, max_b10000, min_b20000, max_b20000, min_b40000, max_b40000,
         min_b60000, max_b60000, min_b80000, max_b80000, min_b100000, max_b100000],
        ['2.85', '3.15', f'{min_b10000:.6f}', f'{max_b10000:.6f}', f'{min_b20000:.6f}', f'{max_b20000:.6f}', 
         f'{min_b40000:.6f}', f'{max_b40000:.6f}', f'{min_b60000:.6f}', f'{max_b60000:.6f}',
         f'{min_b80000:.6f}', f'{max_b80000:.6f}', f'{min_b100000:.6f}', f'{max_b100000:.6f}'],
        rotation=45, fontsize='x-small'
    )
    
    # Add legend in one row with 6 columns
    plt.legend(fontsize='small', ncol=6, loc='upper center',
               bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Add legend in one row with 4 columns
    plt.legend(fontsize='small', ncol=7 , loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)

    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(
    true_value=true_value,
    y_label="Density",
    y_limits=(0, 400),
    file_name="kdensity_plot_10000_100000.png"
)



# Set the true parameter value
true_value = 3

# Calculate min and max values for each variable
min_b100000 = df_small['b_100000'].min()
max_b100000 = df_small['b_100000'].max()

min_b200000 = df_small['b_200000'].min()
max_b200000 = df_small['b_200000'].max()

min_b400000 = df_small['b_400000'].min()
max_b400000 = df_small['b_400000'].max()

min_b600000 = df_small['b_600000'].min()
max_b600000 = df_small['b_600000'].max()

min_b800000 = df_small['b_800000'].min()
max_b800000 = df_small['b_800000'].max()

min_b1000000 = df_small['b_1000000'].min()
max_b1000000 = df_small['b_1000000'].max()

# Create the kernel density plot
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(
        ['b_100000', 'b_200000', 'b_400000', 'b_600000', 'b_800000', 'b_1000000'],
        ['n = 100,000', 'n = 200,000', 'n = 400,000', 'n = 600,000', 'n = 800,000', 'n = 1,000,000']
    ):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(2.85, 3.15, 1000)
        plt.plot(x_vals, kde(x_vals), label=label)

    # Add vertical line at true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {true_value}")

    # Axis limits
    plt.xlim(2.85, 3.15)
    plt.ylim(y_limits)

    # Axis labels
    plt.ylabel(y_label)
    plt.xlabel("")

    # Add x-axis labels with min/max values
    plt.xticks(
        [2.85, 3.15,
         min_b100000, max_b100000,
         min_b200000, max_b200000,
         min_b400000, max_b400000,
         min_b600000, max_b600000,
         min_b800000, max_b800000,
         min_b1000000, max_b1000000],
        ['2.85', '3.15',
         f'{min_b100000:.6f}', f'{max_b100000:.6f}',
         f'{min_b200000:.6f}', f'{max_b200000:.6f}',
         f'{min_b400000:.6f}', f'{max_b400000:.6f}',
         f'{min_b600000:.6f}', f'{max_b600000:.6f}',
         f'{min_b800000:.6f}', f'{max_b800000:.6f}',
         f'{min_b1000000:.6f}', f'{max_b1000000:.6f}'],
        rotation=45, fontsize='x-small'
    )

    # Legend (1 row, 6 columns)
    plt.legend(fontsize='small', ncol=7, loc='upper center',
               bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)

    # Save figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(
    true_value=true_value,
    y_label="Density",
    y_limits=(0, 1600),
    file_name="kdensity_plot_100000_1000000.png"
)




# Set the true parameter value
# Assuming df_small is your dataframe containing the columns for the different sample sizes
# Create the kernel density plot with specific colors and line styles
def plot_combined_kdensity_with_styles(y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Define line styles and colors for each sample size
    line_styles = [
        ('b_100', 'blue', 'solid'),
        ('b_200', 'red', 'dashed'),
        ('b_500', 'green', 'dotted'),
        ('b_1000', 'orange', (0, (5, 1))),  # long dash
        ('b_5000', 'purple', (0, (3, 1, 1, 1))),  # short dash-dot
        ('b_10000', 'brown', 'dashed'),
        ('b_20000', 'navy', 'dotted'),
        ('b_40000', 'cyan', 'solid'),
        ('b_60000', 'magenta', 'dashed'),
        ('b_80000', 'black', 'dotted'),
        ('b_100000', 'blue', (0, (5, 1))),  # long dash
        ('b_200000', 'red', 'solid'),
        ('b_400000', 'green', 'dashed'),
        ('b_600000', 'orange', 'dotted'),
        ('b_800000', 'purple', (0, (5, 2))),  # long dash
        ('b_1000000', 'brown', (0, (3, 1, 1, 1)))  # dash-dot
    ]

    # Plot kernel density for each sample size with the corresponding style
    for col, color, linestyle in line_styles:
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(2.85, 3.15, 1000)
        plt.plot(x_vals, kde(x_vals), label=col.replace('b_', 'n = '), color=color, linestyle=linestyle)

    # Set y-axis limits and labels
    plt.ylim(y_limits)
    plt.ylabel(y_label)
    plt.xlabel("")

    # Set x-axis labels with specific format and limits
    plt.xlim(2.85, 3.15)
    plt.xticks([2.85, 3.15], [f'{2.85:.6f}', f'{3.15:.6f}'])
    
    # Add legend in 8 columns
    plt.legend(fontsize='small', ncol=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), fancybox=True, shadow=True)
    
    # Add title
    plt.title("Convergence of Sample Estimates to True Value (plim)")

    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the combined plot
plot_combined_kdensity_with_styles( y_label="Density", y_limits=(0, 1600), file_name="combined_kdensity_plot.png")
