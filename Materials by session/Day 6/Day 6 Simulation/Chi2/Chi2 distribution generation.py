import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2

# Directory for saving plots
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Chi2"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Function to plot and save Chi-Square PDF for a specific degree of freedom
def plot_and_save_chi_square_pdf(df):
    # Adjust x-axis range dynamically for better scaling
    x_min = -0.05
    if df == 1:
        x_max = 4  # Close-up for df = 1 to highlight the PDF's beginning
    elif df == 2:
        x_max = 15  # Narrower range for df = 2
    elif df < 10:
        x_max = max(5 * df, 25)
    elif df < 30:
        x_max = max(3 * df, 25)
    else:
        x_max = min(2 * df, 25000)  # Cap x-range for large df

    x = np.linspace(x_min, x_max, 500)
    pdf = chi2.pdf(x, df)

    # Handle potential NaN or Inf values in the PDF
    pdf = np.nan_to_num(pdf, nan=0.0, posinf=0.0, neginf=0.0)  # Replace invalid values with 0

    # Calculate the critical value for the top 5% region
    critical_value = chi2.ppf(0.95, df)

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(x, pdf, 'b', lw=2, label="Chi-square PDF")
    plt.title(f'Chi-Square PDF with {df} Degrees of Freedom', fontsize=16)

    # Shade the top 5% area under the PDF in orange
    x_shade = np.linspace(critical_value, x_max, 500)
    y_shade = chi2.pdf(x_shade, df)
    plt.fill_between(x_shade, 0, y_shade, color='orange', alpha=0.7, label='Top 5% Area')

    # Annotate the critical value with a whisker
    plt.annotate(
        f'Critical Value = {critical_value:.2f}',
        xy=(critical_value, chi2.pdf(critical_value, df)),
        xytext=(critical_value + (x_max - critical_value) * 0.1, max(pdf) * 0.5),
        arrowprops=dict(facecolor='black', arrowstyle='->'),
        fontsize=12,
        color='black',
    )

    # Dynamic x and y limits
    plt.xlim([0, x_max])
    plt.ylim([0, max(pdf) * 1.1])  # Add some padding above the max PDF value

    # Labels and legend
    plt.ylabel('PDF', fontsize=14)
    plt.xlabel('x', fontsize=14)
    plt.legend(loc='upper right')

    # Add text annotation at the peak of the curve
    if max(pdf) > 0:  # Only annotate if the PDF is valid
        plt.text(x_max * 0.8, max(pdf) * 0.9, f'm = {df}', ha='center', fontsize=14, color='red')

    # Save the plot to the specified directory
    output_path = os.path.join(output_dir, f'chi2_pdf_df_{df}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close the plot to free memory

# Plot and save Chi-Square PDFs for a range of degrees of freedom
dfs = [1, 2, 3, 4, 5, 10, 15, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
for df in dfs:
    plot_and_save_chi_square_pdf(df)

print(f"Plots saved to: {output_dir}")
