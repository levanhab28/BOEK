import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# Set the current directory
os.chdir(r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Consistency Demonstration")


df_small = pd.read_stata("consistency demonstration.dta")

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
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {3}")
    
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
    plt.legend(fontsize='small', ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(true_value=true_value, y_label="Density", y_limits=(0, 40), file_name="kdensity_plot_100_1000.png")



# Create the kernel density plot with only the smallest and largest min/max pairs labeled
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(['b_10000', 'b_20000', 'b_40000', 'b_60000', 'b_80000', 'b_100000'], 
                          ['n = 10000', 'n = 20000', 'n = 40000', 'n = 60000', 'n = 80000', 'n = 100000']):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(df_small[col].min(), df_small[col].max(), 1000)
        plt.plot(x_vals, kde(x_vals), label=label)
    
    # Add a vertical line at the true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {3}")
    
    # Set y-axis limits
    plt.ylim(y_limits)
    plt.xlim(2.85, 3.15)

    # Determine the smallest and largest min/max values
    min_vals = [df_small[col].min() for col in ['b_10000', 'b_20000', 'b_40000', 'b_60000', 'b_80000', 'b_100000']]
    max_vals = [df_small[col].max() for col in ['b_10000', 'b_20000', 'b_40000', 'b_60000', 'b_80000', 'b_100000']]
    
    smallest_min = min(min_vals)
    largest_max = max(max_vals)

    # Add x-axis labels for the smallest and largest pairs
    plt.xticks([smallest_min, largest_max],
               [f'{smallest_min:.6f}', f'{largest_max:.6f}'],
               rotation=45, fontsize='x-small')
    
    # Add legend in one row with 3 columns
    plt.legend(fontsize='small', ncol=7, loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(true_value=true_value, y_label="Density", y_limits=(0, 400), file_name="kdensity_plot_10000_100000_no_limits.png")




# Create the kernel density plot with only the smallest and largest min/max pairs labeled
def plot_kdensity_with_labels(true_value, y_label, y_limits, file_name):
    plt.figure(figsize=(10, 6))

    # Plot kernel density for each sample size
    for col, label in zip(['b_100000', 'b_200000', 'b_400000', 'b_600000', 'b_800000', 'b_1000000'], 
                          ['n = 100000', 'n = 200000', 'n = 400000', 'n = 600000', 'n = 800000', 'n = 1000000']):
        kde = gaussian_kde(df_small[col].dropna())
        x_vals = np.linspace(df_small[col].min(), df_small[col].max(), 1000)
        plt.plot(x_vals, kde(x_vals), label=label)
    
    # Add a vertical line at the true value
    plt.axvline(x=true_value, color='black', linestyle='--', label=f"True Value = {3}")
    
    # Set y-axis limits
    plt.ylim(y_limits)
    plt.xlim(2.85, 3.15)

    # Determine the smallest and largest min/max values
    min_vals = [df_small[col].min() for col in ['b_100000', 'b_200000', 'b_400000', 'b_600000', 'b_800000', 'b_1000000']]
    max_vals = [df_small[col].max() for col in ['b_100000', 'b_200000', 'b_400000', 'b_600000', 'b_800000', 'b_1000000']]
    
    smallest_min = min(min_vals)
    largest_max = max(max_vals)

    # Add x-axis labels for the smallest and largest pairs
    plt.xticks([smallest_min, largest_max],
               [f'{smallest_min:.6f}', f'{largest_max:.6f}'],
               rotation=45, fontsize='x-small')
    
    # Add y-axis labels and turn off x-axis title
    plt.ylabel(y_label)
    plt.xlabel("")

    # Add legend in one row with 3 columns
    plt.legend(fontsize='small', ncol=7, loc='upper center', bbox_to_anchor=(0.5, -0.15), fancybox=True, shadow=True)
    
    # Save the figure
    plt.savefig(file_name, bbox_inches='tight')
    plt.show()

# Call the function to generate the plot
plot_kdensity_with_labels(true_value=true_value, y_label="Density", y_limits=(0, 1800), file_name="kdensity_plot_100000_1000000_no_limits.png")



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
