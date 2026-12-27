import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2
import os

# Set the current directory
os.chdir(r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Chi2 flag")

# Parameters
dof = 5  # Degrees of freedom for chi-square
num_trials = 1000  # Number of trials
x_standard_normal = np.linspace(-4, 4, 500)
x_chi_square = np.linspace(0, 50, 500)  # Extended x-axis range for chi-square to 50

# Generate the PDFs
pdf_standard_normal = norm.pdf(x_standard_normal)
pdf_chi_square = chi2.pdf(x_chi_square, dof)

# Calculate the 95% confidence interval for chi-square with 5 degrees of freedom
chi_square_95_upper = chi2.ppf(0.975, dof)

# Initialize figures
fig, (ax_normal, ax_chi) = plt.subplots(2, 1, figsize=(8, 12))

# Function to draw random values and update the plots
def update(i):
    # Clear previous plots
    ax_normal.clear()
    ax_chi.clear()

    # Plot the PDFs
    ax_normal.plot(x_standard_normal, pdf_standard_normal, 'b', lw=2)
    ax_chi.plot(x_chi_square, pdf_chi_square, 'g', lw=2)
    ax_normal.set_title('Standard Normal PDF with Random Draws')
    ax_chi.set_title('Chi-Square PDF with Calculated Values')

    # Draw 5 random samples from standard normal
    draws = np.random.normal(0, 1, 5)
    chi_square_value = np.sum(draws**2)

    # Determine annotation text based on chi-square value
    annotation_text = f'{chi_square_value:.2f} - Outlier!' if chi_square_value > chi_square_95_upper else f'{chi_square_value:.2f}'

    # Add random draws box to normal PDF panel
    draw_values = '\n'.join(f'{val:.2f}' for val in draws)
    box_props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax_normal.text(0.95, 0.95, f'Random Draws:\n{draw_values}', transform=ax_normal.transAxes,
                   fontsize=10, verticalalignment='top', horizontalalignment='right', bbox=box_props)

    # Plot random draws on normal PDF panel
    ax_normal.plot(draws, norm.pdf(draws), 'ro', label='Random Draws')

    # Plot and annotate the chi-square value
    ax_chi.plot(chi_square_value, chi2.pdf(chi_square_value, dof), 'ro', label=f'Chi-Square Value: {chi_square_value:.2f}')
    ax_chi.annotate(annotation_text, xy=(chi_square_value, chi2.pdf(chi_square_value, dof)),
                    xytext=(chi_square_value, chi2.pdf(chi_square_value, dof) + 0.005),
                    arrowprops=dict(facecolor='black', shrink=0.05), fontsize=10)

    # Add trial number
    ax_chi.text(0.95, 0.95, f'Trial: {i + 1}', transform=ax_chi.transAxes,
                fontsize=12, verticalalignment='top', horizontalalignment='right', bbox=box_props)

    # Shade upper 5% of chi-square PDF
    x_shade = np.linspace(chi_square_95_upper, 50, 500)
    ax_chi.fill_between(x_shade, 0, chi2.pdf(x_shade, dof), color='orange', alpha=0.5, label='Upper 5%')

    # Set plot limits and labels
    ax_normal.set_xlim([-4, 4])
    ax_normal.set_ylim([0, 0.45])
    ax_normal.set_ylabel('PDF')

    ax_chi.set_xlim([0, 50])
    ax_chi.set_ylim([0, 0.25])
    ax_chi.set_ylabel('PDF')
    ax_chi.set_xlabel('x')

    # Add legends
    ax_normal.legend()
    ax_chi.legend()

    # Save the current frame
    plt.savefig(f'frames/frame_chi2_flag_{i}.png')

# Create a directory for frames if it doesn't exist
os.makedirs('frames', exist_ok=True)

# Generate and save frames for each trial
for i in range(num_trials):
    update(i)

plt.close(fig)  # Close the figure to avoid displaying it
print("Frames generated successfully.")
