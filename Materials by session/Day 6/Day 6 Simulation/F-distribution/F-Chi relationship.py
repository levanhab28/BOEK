import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f, chi2

# Directory for saving plots
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\F-distribution"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Function to plot and save F-distribution PDF alongside Chi-square PDF and 3×F graph
def plot_and_save_f_pdf(dfn, dfd):
    # Adjust x-axis range dynamically for better scaling
    if dfd <= 30:
        x_max = 15  # Narrower range for small dfs
    else:
        x_max = 15  # Cap x-range for large dfs

    x = np.linspace(0, x_max, 500)
    
    # Compute PDFs
    f_pdf = f.pdf(x, dfn, dfd)  # F(3, dfd) PDF
    chi2_pdf = chi2.pdf(x, 3)  # Chi-square (3) PDF
    scaled_f_pdf = f.pdf(x/3, dfn, dfd)/3  # Properly scaled 3 × F(3, dfd)

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(x, f_pdf, 'b', lw=2, label=f'F-distribution PDF (df1 = {dfn}, df2 = {dfd})')  # F(3, dfd)
    plt.plot(x, chi2_pdf, 'g', lw=2, label='Chi-square PDF (df = 3)')  # Chi-square (3)
    plt.plot(x, scaled_f_pdf, 'r--', lw=2, label='3 × F-distribution PDF')  # Scaled F

    plt.title(f'Chi-square (df=3), F (df1={dfn}, df2={dfd}), and 3×F (df1={dfn}, df2={dfd}) PDF', fontsize=16)

    # Dynamic x and y limits
    plt.xlim([0, x_max])
    plt.ylim([0, max(max(chi2_pdf), max(f_pdf), max(scaled_f_pdf)) * 1.1])  # Adjust y-limits dynamically

    # Labels and legend
    plt.ylabel('PDF', fontsize=14)
    plt.xlabel('x', fontsize=14)
    plt.legend(loc='upper right')

    # Save the plot to the specified directory
    output_path = os.path.join(output_dir, f'Chi3_F_3_{dfd}_3xF.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()  # Close the plot to free memory
    print(f"Saved: {output_path}")  # Confirmation message

# Plot and save PDFs for a range of degrees of freedom
dfn = 3  # Fixed numerator degrees of freedom
dfds = [10, 15, 20, 25, 30, 35, 40, 45, 50, 100, 150, 200, 250, 300, 350, 400, 
        450, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
for dfd in dfds:
    plot_and_save_f_pdf(dfn, dfd)

print(f"All plots saved to: {output_dir}")
