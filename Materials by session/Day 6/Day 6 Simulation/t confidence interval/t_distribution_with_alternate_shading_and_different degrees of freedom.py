import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

# Set the directory for saving frames
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\t confidence interval\frames"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Degrees of freedom for t-distribution
degrees_of_freedom = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

# Define the confidence levels
confidence_levels_left = [0.99, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
colors_left = ['red', 'orange', 'yellow', 'green', 'blue', 'indigo', 'violet']

# Create a figure
fig, ax = plt.subplots(figsize=(10, 6))

# Function to save frames for a specific degree of freedom
def save_frame(df, i):
    ax.clear()

    # Adjust the x-axis range based on the degrees of freedom
    if df < 2:
        x = np.linspace(-70, 70, 500)
    elif df < 4:
        x = np.linspace(-10, 10, 500)
    elif df < 10:
        x = np.linspace(-6, 6, 500)
    else:
        x = np.linspace(-4, 4, 500)
    pdf = t.pdf(x, df)

    # Plot the PDF
    ax.plot(x, pdf, 'b', lw=2, label=f't-distribution PDF (df={df})')

    # Define the confidence intervals
    intervals_left = [(t.ppf((1 - conf) / 2, df), t.ppf((1 + conf) / 2, df)) for conf in confidence_levels_left]

    # Iterate through the confidence levels and shade each incremental region for the left tail
    for j in range(i + 1):
        lower_bound_left = intervals_left[j][0]
        color_left = colors_left[j]
        
        if j == 0:
            ax.fill_between(x, pdf, where=(x <= lower_bound_left), color=color_left, alpha=0.7)
        else:
            prev_lower_bound_left = intervals_left[j - 1][0]
            ax.fill_between(x, pdf, where=(x <= lower_bound_left) & (x > prev_lower_bound_left), color=color_left, alpha=0.7)

    # Iterate through the confidence levels for the right tail
    for j in range(i + 1):
        upper_bound_right = intervals_left[j][1]
        color_right = colors_left[j]
        
        if j == 0:
            ax.fill_between(x, pdf, where=(x >= upper_bound_right), color=color_right, alpha=0.7)
        else:
            prev_upper_bound_right = intervals_left[j - 1][1]
            ax.fill_between(x, pdf, where=(x < prev_upper_bound_right) & (x >= upper_bound_right), color=color_right, alpha=0.7)

    confidence_level = confidence_levels_left[i]
    alpha = 1 - confidence_level

    # Annotate the confidence interval as a percentile and alpha with larger font size, positioned at the top
    ax.text(x[0] + 0.15, 0.42, f'Confidence Interval: {int(confidence_level * 100)}%', ha='left', fontsize=14)
    ax.text(x[-1] - 0.5, 0.42, f'α = {alpha:.2f}', ha='right', fontsize=14)

    # Annotate the critical values on the horizontal axis with larger font size and steeper whiskers
    # Lower bound annotation
    ax.annotate(
        f'$t_{{\\alpha/2}} = {lower_bound_left:.3f}$',
        xy=(lower_bound_left, 0),  # Arrow points to the critical value
        xytext=(lower_bound_left - (x[-1] - x[0]) * 0.08, 0.15),  # Steeper whisker: reduce horizontal offset, increase vertical offset
        arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5),
        ha='center',
        fontsize=12
    )

    # Upper bound annotation
    ax.annotate(
        f'$t_{{\\alpha/2}} = {upper_bound_right:.3f}$',
        xy=(upper_bound_right, 0),  # Arrow points to the critical value
        xytext=(upper_bound_right + (x[-1] - x[0]) * 0.08, 0.15),  # Steeper whisker: reduce horizontal offset, increase vertical offset
        arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5),
        ha='center',
        fontsize=12
    )

    # Set limits and labels
    ax.set_xlim([x[0], x[-1]])  # Dynamically adjust limits
    ax.set_ylim([0, 0.45])
    ax.set_ylabel('PDF', fontsize=14)
    ax.set_xlabel('x', fontsize=14)
    ax.legend(loc='upper center')  # Added legend with degrees of freedom

    # Save each frame as a PNG file in the specified directory
    plt.savefig(os.path.join(output_dir, f't_distribution_frame_{df}_{i}.png'))

# Loop through each degree of freedom and save frames
for df in degrees_of_freedom:
    for i in range(len(confidence_levels_left)):
        save_frame(df, i)

print(f"Frames saved to: {output_dir}")
