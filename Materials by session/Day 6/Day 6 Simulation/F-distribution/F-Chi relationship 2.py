import os
import numpy as np
import matplotlib.pyplot as plt
from seaborn import kdeplot

# Directory for saving plots
output_dir = r"D:\OneDrive\Teaching\VGU\BOEK\2024\Materials by Day\Day 4\Kernel Density"
os.makedirs(output_dir, exist_ok=True)  # Create the directory if it doesn't exist

# Step 1: Set the number of observations
n_obs = 1000000

# Step 2: Set the random seed for reproducibility
np.random.seed(1234)

# List of denominator degrees of freedom
dfds = [10, 15, 20, 25, 30, 35, 40, 45, 50, 100, 150, 200, 250, 300, 350, 400, 
        450, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

# Step 3: Loop over each denominator degree of freedom
for dfd in dfds:
    # Generate chi-square distributed random variables for numerator and denominator
    chi1 = np.random.chisquare(3, n_obs)  # Numerator with 3 degrees of freedom
    chi2_den = np.random.chisquare(dfd, n_obs)  # Denominator with variable degrees of freedom

    # Generate the F-distributed random variable
    F = (chi1 / 3) / (chi2_den / dfd)  # F(3, dfds)

    # Generate the scaled F-distribution (3 × F)
    F2 = 3 * F

    # Plot the kernel densities
    plt.figure(figsize=(10, 6))
    kdeplot(F, color="blue", linestyle="solid", label=fr"$F(3, {dfd})$")
    kdeplot(chi1, color="red", linestyle="dashed", label=fr"$\chi^2(3)$")
    kdeplot(F2, color="black", linestyle="dashdot", label=fr"$3 \times F(3, {dfd})$")

    # Set x-axis range to [0, 15]
    plt.xlim([0, 15])

    # Add titles and labels
    plt.title(rf"Kernel Density of $F(3, {dfd})$, $\chi^2(3)$, and $3 \times F(3, {dfd})$", fontsize=16)
    plt.xlabel("Value", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.legend(loc="upper right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Save the plot to the specified directory
    output_path = os.path.join(output_dir, f"kernel_density_dfd_{dfd}.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()  # Close the plot to free memory

    print(f"Saved: {output_path}")

print(f"All plots saved to: {output_dir}")
