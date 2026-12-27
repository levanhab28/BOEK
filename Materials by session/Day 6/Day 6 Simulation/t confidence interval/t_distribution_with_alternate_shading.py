import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

# Set the directory for saving frames
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\t confidence interval\frames"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Parameters
n = 6  # Degrees of freedom for t-distribution
x = np.linspace(-4, 4, 500)
pdf = t.pdf(x, n)

# Define the confidence levels
confidence_levels_left = [0.99, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
confidence_levels_right = confidence_levels_left  # Same order for right tail

# Define the intervals for left and right tails
intervals_left = [(t.ppf((1 - conf) / 2, n), t.ppf((1 + conf) / 2, n)) for conf in confidence_levels_left]
intervals_right = intervals_left  # Same intervals for right tail

# Define the colors for shading for left and right tails
colors_left = ['red', 'orange', 'yellow', 'green', 'blue', 'indigo', 'violet']
colors_right = colors_left  # Same color order for right tail

# Create a figure
fig, ax = plt.subplots(figsize=(10, 6))

def save_frame(i):
    ax.clear()

    # Plot the PDF
    ax.plot(x, pdf, 'b', lw=2, label=f't-distribution PDF (df={n})')
    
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
        upper_bound_right = intervals_right[j][1]
        color_right = colors_right[j]
        
        if j == 0:
            ax.fill_between(x, pdf, where=(x >= upper_bound_right), color=color_right, alpha=0.7)
        else:
            prev_upper_bound_right = intervals_right[j - 1][1]
            ax.fill_between(x, pdf, where=(x < prev_upper_bound_right) & (x >= upper_bound_right), color=color_right, alpha=0.7)

    confidence_level = confidence_levels_left[i]
    alpha = 1 - confidence_level

    # Annotate the confidence interval as a percentile and alpha with larger font size, positioned at the top
    ax.text(-3.8, 0.42, f'Confidence Interval: {int(confidence_level * 100)}%', ha='left', fontsize=14)
    ax.text(3.8, 0.42, f'α = {alpha:.2f}', ha='right', fontsize=14)

    # Annotate the critical values on the horizontal axis with larger font size
    ax.annotate(f'$t_{{\\alpha/2}} = {lower_bound_left:.3f}$', xy=(lower_bound_left, 0), xytext=(lower_bound_left, 0.05),
                arrowprops=dict(facecolor='black', arrowstyle='->'), ha='center', fontsize=12)
    ax.annotate(f'$t_{{\\alpha/2}} = {upper_bound_right:.3f}$', xy=(upper_bound_right, 0), xytext=(upper_bound_right, 0.05),
                arrowprops=dict(facecolor='black', arrowstyle='->'), ha='center', fontsize=12)

    # Set limits and labels
    ax.set_xlim([-4, 4])
    ax.set_ylim([0, 0.45])
    ax.set_ylabel('PDF', fontsize=14)
    ax.set_xlabel('x', fontsize=14)
    ax.legend(loc='upper center')  # Added legend with degrees of freedom

    # Save each frame as a PNG file in the specified directory
    plt.savefig(os.path.join(output_dir, f't_distribution_frame_{i}.png'))

# Save each frame
for i in range(len(confidence_levels_left)):
    save_frame(i)

print(f"Frames saved to: {output_dir}")
