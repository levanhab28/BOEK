import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, t

# Set the current directory
os.chdir(r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\t-normal cdf")

# Create the frames directory if it doesn't exist
os.makedirs('frames', exist_ok=True)

# Degrees of freedom with the specified ranges
degrees_of_freedom = list(range(1, 11)) + list(range(20, 101, 10)) + list(range(200, 1001, 100))

# Create a figure
fig, ax = plt.subplots(figsize=(10, 6))

# Save each frame as an image file
for df in degrees_of_freedom:
    ax.clear()

    # Define the x-axis range
    x = np.linspace(-4, 4, 500)

    # Calculate the PDF of the standard normal distribution
    cdf_standard_normal = norm.cdf(x)
    ax.plot(x, cdf_standard_normal, 'b-', lw=2, label='Standard Normal')

    # Calculate the PDF of the t-distribution with df degrees of freedom
    cdf_t_distribution = t.cdf(x, df)
    ax.plot(x, cdf_t_distribution, 'r--', lw=2, label=f't-distribution (df={df})')

    # Annotate the plot
    ax.set_title(f'Comparison of Standard Normal and t-Distribution (df={df})', fontsize=16)
    ax.set_xlim([-4, 4])
    ax.set_ylim([0, 1.1])
    ax.set_ylabel('PDF', fontsize=14)
    ax.set_xlabel('x', fontsize=14)
    
    # Add legend
    ax.legend(loc='upper left')

    # Save each frame as a PNG file in the frames directory
    plt.savefig(f'frames/t_normal_frame_cdf{df}.png')

print("Frames saved to the 'frames' folder.")
