import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Set the directory for saving frames
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Normal confidence interval\frames"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Define the confidence levels
confidence_levels_left = [0.99, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
confidence_levels_right = confidence_levels_left  # Same order for right tail

# Define the intervals for left and right tails
intervals_left = [(norm.ppf((1 - conf) / 2), norm.ppf((1 + conf) / 2)) for conf in confidence_levels_left]
intervals_right = intervals_left  # Same intervals for right tail

# Define the colors for shading for left and right tails
colors_left = ['red', 'orange', 'yellow', 'green', 'blue', 'indigo', 'violet']
colors_right = colors_left  # Same color order for right tail

# Create a function to generate normal distribution frames for different x-axis ranges
def save_normal_frames(x_range, prefix):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.linspace(x_range[0], x_range[1], 500)
    pdf = norm.pdf(x)

    def save_frame(i):
        ax.clear()

        # Plot the PDF
        ax.plot(x, pdf, 'b', lw=2)
        
        # Iterate through the confidence levels and shade each incremental region for the left tail
        for j in range(i + 1):
            lower_bound_left = intervals_left[j][0]
            color_left = colors_left[j]
            
            if j == 0:
                ax.fill_between(x, pdf, where=(x <= lower_bound_left), color=color_left, alpha=1.0)
            else:
                prev_lower_bound_left = intervals_left[j - 1][0]
                ax.fill_between(x, pdf, where=(x <= lower_bound_left) & (x > prev_lower_bound_left), color=color_left, alpha=1.0)

        # Iterate through the confidence levels for the right tail
        for j in range(i + 1):
            upper_bound_right = intervals_right[j][1]
            color_right = colors_right[j]
            
            if j == 0:
                ax.fill_between(x, pdf, where=(x >= upper_bound_right), color=color_right, alpha=1.0)
            else:
                prev_upper_bound_right = intervals_right[j - 1][1]
                ax.fill_between(x, pdf, where=(x < prev_upper_bound_right) & (x >= upper_bound_right), color=color_right, alpha=1.0)

        confidence_level = confidence_levels_left[i]
        alpha = 1 - confidence_level

        # Annotate the confidence interval as a percentile and alpha with larger font size, positioned at the top
        ax.text(x_range[0] + 1, 0.42, f'Confidence Interval: {int(confidence_level * 100)}%', ha='left', fontsize=14)
        ax.text(x_range[1] - 1, 0.42, f'α = {alpha:.2f}', ha='right', fontsize=14)

        # Annotate the critical values with steeper whiskers
        whisker_length = (x_range[1] - x_range[0]) * 0.08  # Reduced horizontal offset for steeper whiskers
        vertical_offset = 0.2  # Increased vertical offset for steeper appearance

        # Lower bound annotation
        ax.annotate(
            f'$z_{{\\alpha/2}} = {lower_bound_left:.3f}$',
            xy=(lower_bound_left, 0),
            xytext=(lower_bound_left - whisker_length, vertical_offset),  # Position annotation steeper to the left
            arrowprops=dict(facecolor='red', arrowstyle='->', lw=1.5),
            ha='center',
            fontsize=12
        )

        # Upper bound annotation
        ax.annotate(
            f'$z_{{\\alpha/2}} = {upper_bound_right:.3f}$',
            xy=(upper_bound_right, 0),
            xytext=(upper_bound_right + whisker_length, vertical_offset),  # Position annotation steeper to the right
            arrowprops=dict(facecolor='red', arrowstyle='->', lw=1.5),
            ha='center',
            fontsize=12
        )

        # Set limits and labels
        ax.set_xlim(x_range)
        ax.set_ylim([0, 0.45])
        ax.set_ylabel('PDF', fontsize=14)
        ax.set_xlabel('x', fontsize=14)

        # Save each frame as a PNG file in the specified directory with the given prefix
        plt.savefig(os.path.join(output_dir, f'{prefix}_frame_{i}.png'))

    # Save frames for all confidence levels
    for i in range(len(confidence_levels_left)):
        save_frame(i)
    plt.close(fig)

# Generate normal frames for [-70, 70], [-15, 15], [-6, 6], and [-4, 4] ranges
save_normal_frames(x_range=[-70, 70], prefix='conf_interval_70')
save_normal_frames(x_range=[-15, 15], prefix='conf_interval_15')
save_normal_frames(x_range=[-6, 6], prefix='conf_interval_6')
save_normal_frames(x_range=[-4, 4], prefix='conf_interval')

print(f"Frames saved to: {output_dir}")
