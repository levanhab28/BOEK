# -*- coding: utf-8 -*-
# EXERCISE C4 (ATTEND) - OLS REGRESSION
# SPYDER: click inside a block (between two '# %%' lines), press Shift+Enter to run that block and move to the next.
# Ctrl+Enter (Windows) / Cmd+Enter (Mac) runs the block and stays. F5 runs the whole file.

# %%
#  EXERCISE C4 (ATTEND) - OLS REGRESSION 
#  Model:  atndrte = b0 + b1*priGPA + b2*ACT + u

# %%
# Run this in the CONSOLE (bottom-right) of Spyder, NOT in the file:  !pip install xlrd   (or in Anaconda Prompt / Terminal: pip install xlrd)

# %%
# IMPORT LIBRARIES (run this first)
import os                      # library for working with folders/files on your computer
import numpy as np             # library for calculations with numbers and matrices
import pandas as pd            # library for reading and handling data tables (like Excel inside Python)

# %%
path = r"E:\VGU\BOEK\PS1 Data\attend.xls"   # full path of the Excel file (the r before the quote makes Python treat \ as a normal character)
# >> If your file is somewhere else or has a different extension (e.g. attend.xls), just edit this line.

# %%
df = pd.read_excel(path, header=None)  # open and read the Excel file and store its data in the variable df; 
                                       # header=None = "the first row is already data, NOT column name

# %%
print(df.head())          # print the first 5 rows to see what the raw file looks like

# %%
print(df.shape)          # print the size of the table: (number of rows, number of columns)

# %%
# >> Result: (680, 11) = 680 students and 11 unnamed columns

# %%
# NAME THE COLUMNS USING THE CODEBOOK

# %%
des_path = r"E:\VGU\BOEK\PS1 Data\ATTEND.DES"           # full path of the codebook (description) file

# %%
print(open(des_path).read())                              # open the text file, read all its text, and print it

# %%
#Result: 680 observations and the numbered list of 11 variables

# %%
names = ["attend", "termGPA", "priGPA", "ACT", "final", "atndrte",
         "hwrte", "frosh", "soph", "skipped", "stndfnl"]  # the 11 variable names, typed in the SAME ORDER as the list in ATTEND.DES

# %%
print(df.head())

# %%
df.columns = names        # give the columns of df these names (replace the numbers 0, 1, ..., 10)

# %%
print(df.head())

# %%
print(df[["attend", "termGPA", "priGPA"]].head())

# %%
# QUESTION (i): MINIMUM, MAXIMUM AND AVERAGE VALUES

# %%
print(df[["atndrte", "priGPA", "ACT"]].min())             # find the smallest value of each variable

# %%
# >> Result: smallest atndrte = 6.25 (one student attended only 6.25% of classes); smallest priGPA = 0.857; smallest ACT = 13.

# %%
print(df[["atndrte", "priGPA", "ACT"]].max())         # find the largest value of each variable

# %%
# Result: largest atndrte = 100 (attended every class); largest priGPA = 3.93; largest ACT = 32.

# %%
print(df[["atndrte", "priGPA", "ACT"]].mean())            # compute the average of each variable

# %%
# Result: mean atndrte = 81.71 (the average student attends about 82% of classes); mean priGPA = 2.587; mean ACT = 22.51.

# %%
print(df[["atndrte", "priGPA", "ACT"]].agg(["min", "max", "mean"]))  # put the three statistics above into ONE table (another way, same result)

# %%
# QUESTION (ii): ESTIMATE  atndrte = b0 + b1*priGPA + b2*ACT + u  BY OLS
# Idea of OLS (Ordinary Least Squares): find the straight line (plane) that is "closest" to the data points,
# by choosing b0, b1, b2 so that the SUM OF SQUARED ERRORS is as small as possible.

# %%
y = df["atndrte"].values                 # y = dependent variable (what we want to explain/predict), taken out as a list of numbers

# %%
X = np.column_stack([np.ones(len(df)), df["priGPA"].values, df["ACT"].values])  
# X = matrix of explanatory variables: a column of 1s (for the intercept b0), a priGPA column, an ACT column

# %%
print(X[:3])

# %%
beta = np.linalg.inv(X.T @ X) @ X.T @ y                 
# THE OLS FORMULA:  beta = (X'X)^(-1) X'y ; np.linalg.inv() computes the inverse matrix (the "^-1") -> gives the vector of coefficients [b0, b1, b2]

# %%
print("b0 (intercept) =", round(beta[0], 4))           # print the intercept b0, rounded to 4 decimals
# >> Result: b0 = 75.7004. When priGPA = 0 and ACT = 0, the model predicts an attendance rate of 75.70%.

# %%
print("b1 (priGPA)    =", round(beta[1], 4))              # print the coefficient of priGPA
# >> Result: b1 = 17.2606. Holding ACT fixed, if priGPA rises by 1 point, attendance rate rises by 17.26 percentage points on average.

# %%
print("b2 (ACT)       =", round(beta[2], 4))              # print the coefficient of ACT
# >> Result: b2 = -1.7166. Holding priGPA fixed, if ACT rises by 1 point, attendance rate FALLS by 1.72 percentage points on average.

# %%
print(f"atndrte_hat = {beta[0]:.2f} + {beta[1]:.2f} priGPA - {abs(beta[2]):.2f} ACT") 
# print the estimated equation (f"..." inserts numbers into text; :.2f = 2 decimals)

# %%
# CROSS-CHECK WITH statsmodels

# %%
import statsmodels.formula.api as smf

# %%
model = smf.ols("atndrte ~ priGPA + ACT", data=df).fit()  
# run OLS in ONE line: "atndrte ~ priGPA + ACT" reads "atndrte is explained by priGPA and ACT"

# %%
print(model.summary())

# %%
# ---- MEANING OF THE INTERCEPT

# %%
print("Smallest priGPA in the sample:", df["priGPA"].min(), "| Smallest ACT in the sample:", df["ACT"].min()) 
# check whether any student has priGPA = 0 and ACT = 0
# >> Result: smallest priGPA = 0.857; smallest ACT = 13. No student has priGPA = 0 or ACT = 0.

# %%
# CONCLUSION: b0 = 75.70 is the predicted attendance rate for a student with priGPA = 0 and ACT = 0 - a situation that does NOT exist

# %%
# QUESTION (iii): DISCUSS THE SLOPE COEFFICIENTS. ANY SURPRISES?

# %%
print(df[["priGPA", "ACT"]].corr())              # compute the correlation between priGPA and ACT (from -1 to +1)

# %%
# priGPA and ACT have a moderate positive correlation (0.35): students with ACT scores tend to have higher GPAs too.

# %%
# b1 > 0: students with a higher previous GPA attend more - sensible.
""" b2 < 0: THE SURPRISE. We would expect stronger students (high ACT) to attend as much or more, but the result says that for the same priGPA, 
    a higher ACT goes with LOWER attendance. A possible explanation: high-ability students feel they "do not need" to attend every class.
    The phrase "holding priGPA fixed" is important: this is the separate effect of ACT after removing the influence of priGPA
"""

# %%
# QUESTION (iv): PREDICTED atndrte WHEN priGPA = 3.65 AND ACT = 20

# %%
pred_iv = beta[0] + beta[1] * 3.65 + beta[2] * 20         # plug priGPA = 3.65, ACT = 20 into the estimated equation

# %%
print("Predicted atndrte (priGPA=3.65, ACT=20):", round(pred_iv, 2))  # print the prediction

# %%
# Result: 104.37. This number is NONSENSE because an attendance rate can be at most 100%!

# %%
match = df[(df["priGPA"] == 3.65) & (df["ACT"] == 20)]    # filter the students with EXACTLY priGPA = 3.65 AND ACT = 20 (the & sign means "and")

# %%
print("Number of students with priGPA=3.65 and ACT=20:", len(match))  # count the students found

# %%
print(match[["priGPA", "ACT", "atndrte"]])                # print these students' information

# %%
""" 
Result: exactly 1 student (priGPA = 3.65, ACT = 20), whose ACTUAL attendance rate = 87.5%.
The model predicts 104.37 but the truth is 87.5 => error (residual) = 87.5 - 104.37 = -16.87 percentage points.
In this sample, it is rare to have students with high GPA but low ACT
"""

# %%
# QUESTION (v): STUDENT A (priGPA = 3.1, ACT = 21) VS STUDENT B (priGPA = 2.1, ACT = 26)

# %%
pred_A = beta[0] + beta[1] * 3.1 + beta[2] * 21           # predicted attendance rate of student A
pred_B = beta[0] + beta[1] * 2.1 + beta[2] * 26           # predicted attendance rate of student B
print("Student A predicted:", round(pred_A, 2))           # print A's prediction
print("Student B predicted:", round(pred_B, 2))           # print B's prediction

# %%
# >> Result: student A = 93.16%; student B = 67.32%.

# %%
diff = pred_A - pred_B                                    # difference between the predictions for A and B
print("Difference A - B:", round(diff, 2), "percentage points")  # print the difference

# %%
# Result: 25.84 percentage points. Student A is predicted to attend about 25.8 percentage points more than student B.
