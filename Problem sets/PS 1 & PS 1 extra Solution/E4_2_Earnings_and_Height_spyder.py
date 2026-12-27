# -*- coding: utf-8 -*-
# EXERCISE E4.2 (Stock-Watson, Chapter 4) - EARNINGS AND HEIGHT
# SPYDER: click inside a block (between two '# %%' lines), press Shift+Enter to run that block and move to the next.
# Ctrl+Enter (Windows) / Cmd+Enter (Mac) runs the block and stays. F5 runs the whole file.

# %%
# EXERCISE E4.2 (Stock-Watson, Chapter 4) - EARNINGS AND HEIGHT
# Data: Earnings_and_Height (US workers, 1994). Question: how are earnings related to height?
# How to use: run the cells one by one, from top to bottom (click inside a block, press Shift+Enter; in Spyder a block = the code between two "# %%" lines).
# A comment NEXT TO a command explains the COMMAND. A comment cell that starts with  # >>  explains the RESULT of the cell above.

# %%
# SETUP 1: this Excel file has a special format that the default reader cannot open, so we install a second reader called "calamine" (only once).
# Run the next cell, then restart the kernel (Spyder: Consoles -> Restart kernel) if Python still cannot find it.

# %%
# Run this in the CONSOLE (bottom-right) of Spyder, NOT in the file:  !pip install --upgrade pip   (or in Anaconda Prompt / Terminal: pip install --upgrade pip)

# %%
# Run this in the CONSOLE (bottom-right) of Spyder, NOT in the file:  !pip install python-calamine   (or in Anaconda Prompt / Terminal: pip install python-calamine)

# %%
import numpy as np                  # library for calculations with numbers and matrices

# %%
import pandas as pd                 # library for reading and handling data tables (like Excel inside Python)

# %%
import matplotlib.pyplot as plt     # library for drawing graphs

# %%
path = r"E:\VGU\BOEK\BOEK_2026_Problem_Set 1 extra\Earnings_and_Height.xlsx"   # full path of the Excel file (the r before the quote makes Python treat \ as a normal character)
# >> If your file is somewhere else, just edit this line.

# %%
df = pd.read_excel(path, engine="calamine")    # open the Excel file and store its data in the variable df

# %%
print(df.head())                    # print the first 5 rows to see what the data look like

# %%
# >> Result: a table with one row per worker and one column per variable. Unlike the ATTEND file, this file HAS column names in its first row,
# >> so we do not need to type the names ourselves

# %%
print(df.shape)                     # print the size of the table: (number of rows, number of columns)

# %%
# >> Result: (17870, 11) = 17,870 workers (observations) and 11 variables. We write n = 17,870.

# %%
print(df.columns.tolist())           # print the names of all columns

# %%
# Result: ['sex', 'age', 'mrd', 'educ', 'cworker', 'region', 'race', 'earnings', 'height', 'weight', 'occupation'].

# %%
print(df.isna().sum().sum())        # count ALL empty cells (missing data) in the whole table

# %%
# >> Result: 0 = no missing data, so all 17,870 workers can be used.

# %%
# -------------------------------------------------------------------------------------
# QUESTION (a): FIND THE MEDIAN HEIGHT IN THE SAMPLE
# -------------------------------------------------------------------------------------

# %%
print(df["height"].median())        # median = the middle value: sort all heights, take the one in the middle

# %%
# >> Result: 67.0 inches. Half of the workers are 67 inches or shorter, and half are 67 inches or taller.

# %%
# -------------------------------------------------------------------------------------
# QUESTION (b): COMPARE SHORTER AND TALLER WORKERS
# -------------------------------------------------------------------------------------

# %%
short = df[df["height"] <= 67]["earnings"]   # keep only the workers whose height is at most 67 inches, and take their earnings (<= means "less than or equal to")

# %%
tall = df[df["height"] > 67]["earnings"]     # keep only the workers who are taller than 67 inches, and take their earnings

# %%
print(len(short), len(tall))        # count how many workers are in each group (len = length = number of values)

# %%
# >> Result: 10,114 workers are at most 67 inches tall and 7,756 are taller than 67 inches. (10,114 + 7,756 = 17,870, so nobody is missing.)

# %%
print(round(short.mean(), 2))       # (i) average earnings of workers at most 67 inches tall, rounded to 2 decimals

# %%
# >> Result: 44,488.44. Part (i): workers who are at most 67 inches tall earn about $44,488 per year on average.

# %%
print(round(tall.mean(), 2))        # (ii) average earnings of workers taller than 67 inches

# %%
# >> Result: 49,987.88. Part (ii): workers taller than 67 inches earn about $49,988 per year on average.

# %%
diff = tall.mean() - short.mean()   # (iii) the difference in average earnings: taller group minus shorter group

# %%
print(round(diff, 2))               # print the difference

# %%
# >> Result: 5,499.44. In this sample, taller workers earn about $5,499 more per year on average than shorter workers.

# %%
se_diff = np.sqrt(short.var() / len(short) + tall.var() / len(tall))   # standard error of the difference: how much the difference would "wobble" from sample to sample

# %%
print(round(se_diff, 2))            # print the standard error

# %%
# >> Result: 404.67. A small standard error compared with the difference (5,499.44) means the difference is estimated quite precisely.

# %%
ci_low = diff - 1.96 * se_diff      # lower end of the 95% confidence interval = difference - 1.96 x standard error

# %%
ci_high = diff + 1.96 * se_diff     # upper end of the 95% confidence interval = difference + 1.96 x standard error

# %%
print(round(ci_low, 2), round(ci_high, 2))   # print both ends of the interval

# %%
# >> Result: 95% confidence interval = [4,706.28, 6,292.60].
# >> Answer to (iii): YES, taller workers earn more on average, by about $5,499 per year. We are 95% confident that the true difference is between $4,706 and $6,293.
# >> The interval does not contain 0, so the difference is statistically significant (not just random chance).
# >> Careful: this shows that height and earnings are ASSOCIATED. It does not prove that being taller CAUSES higher earnings (see question h).

# %%
# -------------------------------------------------------------------------------------
# QUESTION (c): SCATTERPLOT OF EARNINGS ON HEIGHT. WHY ARE THE POINTS ON HORIZONTAL LINES?
# -------------------------------------------------------------------------------------

# %%
plt.scatter(df["height"], df["earnings"], s=10, alpha=0.3)   # draw one dot per worker: x = height, y = earnings (s = dot size, alpha = transparency)
plt.xlabel("Height (inches)")        # label of the horizontal axis
plt.ylabel("Annual earnings ($2012)")   # label of the vertical axis
plt.title("Earnings and Height")     # title of the graph
plt.show()                           # show the graph (all the plt lines must be in ONE cell, otherwise the graph is lost)

# %%
# >> Result: a cloud of dots with a very weak upward tilt, arranged in horizontal rows.
# >> The rows exist because earnings take only a few distinct values (see the next cell), so many workers have exactly the same earnings.

# %%
print(df["earnings"].nunique())     # count how many DIFFERENT values the variable earnings takes

# %%
# >> Result: 23. There are only 23 different earnings values among 17,870 workers.

# %%
print(df["earnings"].value_counts().head())   # count how many workers have each earnings value, and show the 5 most common values

# %%
# >> Result: a list of earnings values with the number of workers at each value. For example 84,054.75 is shared by 5,566 workers.
# >> Explanation: the data description says that in the survey, earnings were reported in 23 BRACKETS (for example $26,000-$30,000).
# >> Every worker in the same bracket was assigned the same average value of earnings. So workers in one bracket all have identical earnings,
# >> and their dots line up on one horizontal line. 23 brackets = 23 horizontal lines.

# %%
# -------------------------------------------------------------------------------------
# QUESTION (d): REGRESSION OF EARNINGS ON HEIGHT (OLS)
# Model:  earnings = b0 + b1 * height + u
# OLS chooses b0 and b1 so that the sum of squared errors (distance between the real earnings and the line) is as small as possible.
# -------------------------------------------------------------------------------------

# %%
import statsmodels.formula.api as smf   # library for regressions; smf.ols() runs OLS using a formula such as "earnings ~ height"

# %%
model = smf.ols("earnings ~ height", data=df).fit()  
# run OLS: the formula "earnings ~ height" reads "earnings is explained by height" (the intercept b0 is added automatically); 
# .fit() does the calculation

# %%
print(model.summary())              # print the regression summary table

# %%
# >> Result: the regression summary table. The parts we need:
# >>   Top part:   R-squared = 0.011            No. Observations = 17,870
# >>   Middle part (one row per coefficient, block form):
# >>                  coef        std err         t        P>|t|      [0.025       0.975]
# >>   Intercept     -512.73      3386.86     -0.151     0.880     -7151.30      6125.83
# >>   height         707.67        50.49     14.016     0.000       608.71       806.64
# >> How to read it:
# >>   coef = the estimated coefficient (Intercept = b0, height = b1).          std err = its standard error (how much it "wobbles").
# >>   t = coef / std err. If |t| > 2 the coefficient is statistically different from 0.   P>|t| = p-value (a value below 0.05 means significant).
# >>   [0.025, 0.975] = 95% confidence interval of the coefficient.
# >> Estimated line:  earnings_hat = -512.73 + 707.67 x height
# >> (The exact decimals in your table may differ slightly in the last digit because of rounding.)

# %%
"""
Result: b1 = 707.67. Part (i): the estimated slope is 707.67. Interpretation: one more inch of height is associated with
 $707.67 more annual earnings on average. Estimated line:  earnings_hat = -512.73 + 707.67 x height
"""

# %%
print(round(model.params["height"], 2))   # (i) the estimated slope b1: take the coefficient called "height" from the stored results

# %%
print(round(model.params["Intercept"] + model.params["height"] * 67, 2))   # (ii) predicted earnings of a worker who is 67 inches tall: b0 + b1 x 67

# %%
print(round(model.params["Intercept"] + model.params["height"] * 70, 2))   # (ii) predicted earnings of a worker who is 70 inches tall: b0 + b1 x 67

# %%
print(round(model.params["Intercept"] + model.params["height"] * 65, 2))   # (ii) predicted earnings of a worker who is 65 inches tall: b0 + b1 x 67

# %%
print(round(np.sqrt(model.mse_resid), 2))  
# standard error of the regression (SER) = square root of the mean squared residual;

# %%
"""
Result: 26777.24. SER: a typical worker's real earnings differ from the line by about $26,777. 
This is large, so height alone predicts earnings poorly 
(also see R-squared = 0.011 in the table: height explains only about 1.1% of the differences in earnings, the other 98.9% comes from other factors.)
"""

# %%
# -------------------------------------------------------------------------------------
# QUESTION (e): WHAT IF HEIGHT IS MEASURED IN CENTIMETERS INSTEAD OF INCHES?
# -------------------------------------------------------------------------------------

# %%
df["height_cm"] = df["height"] * 2.54      # create a new column: height in centimeters (1 inch = 2.54 cm)

# %%
model_cm = smf.ols("earnings ~ height_cm", data=df).fit()   # run the regression of earnings on height in cm

# %%
print(model_cm.summary())              # print the regression summary table

# %%
print(round(model_cm.params["height_cm"], 2))       # (i) the estimated slope

# %%
# >> Result: 278.61. Part (i): one more CENTIMETER is associated with $278.61 more earnings.
# >> Why smaller? 1 cm is a smaller step than 1 inch, so the slope shrinks by the same factor: 707.67 / 2.54 = 278.61.

# %%
print(round(model_cm.params["Intercept"], 2))       # (ii) the estimated intercept

# %%
"""
Result: -512.73. Part (ii): the intercept is the same as in inches (-512.73),
because it is the predicted earnings at height = 0, and zero is zero in any unit.
"""

# %%
print(round(model_cm.rsquared, 4))       # (iii) R-squared

# %%
""" 
Result: 0.0109. Part (iii): R-squared is unchanged. Changing the unit does not change how well the line fits the data 
(the fitted values are the same)
"""

# %%
print(round(np.sqrt(model_cm.mse_resid), 2))      # (iv) standard error of the regression

# %%
# >> Result: 26777.24. Part (iv): SER is unchanged, for the same reason: it is measured in dollars (the unit of y), and y did not change.

# %%
# -------------------------------------------------------------------------------------
# QUESTION (f): REGRESSION FOR FEMALE WORKERS ONLY
# -------------------------------------------------------------------------------------

# %%
female = df[df["sex"] == 0]          # keep only the rows where sex = 0 (female); == means "is equal to"

# %%
model_f = smf.ols("earnings ~ height", data=female).fit()   # run the regression of earnings on height for women only

# %%
print(model_f.summary())              # print the regression summary table

# %%
print(round(model_f.params["height"], 2), int(model_f.nobs))   # (i) print the slope and the number of women (nobs = number of observations)

# %%
"""
Result: 511.22 9974. Part (i): among women, one more inch of height is associated with $511.22 more annual earnings. 
There are 9,974 women in the sample.
"""

# %%
print(round(female["height"].mean(), 2), round(female["earnings"].mean(), 2))   # average height and average earnings of women

# %%
# >> Result: 64.49 inches and 45,621.00 dollars: the average woman.

# %%
print(round(model_f.params["Intercept"] + model_f.params["height"] * female["height"].mean(), 2))   
# predicted earnings of a woman with the AVERAGE height: b0 + b1 x (average height)

# %%
print(round(model_f.params["Intercept"] + model_f.params["height"] * (female["height"].mean() + 1), 2))   
# predicted earnings of a woman who is 1 inch taller than the average woman: b0 + b1 x (average height + 1)

# %%
# >> Result: 45,621.00, exactly the average earnings of women. (An OLS line always passes through the point of the averages.)
# >> Part (ii): a woman who is 1 inch taller than the average woman has predicted earnings of (average + b1)

# %%
# -------------------------------------------------------------------------------------
# QUESTION (g): REPEAT (f) FOR MALE WORKERS
# -------------------------------------------------------------------------------------

# %%
male = df[df["sex"] == 1]            # keep only the rows where sex = 1 (male)

# %%
model_m = smf.ols("earnings ~ height", data=male).fit()   # run the regression of earnings on height for men only

# %%
print(model_m.summary())

# %%
print(round(model_m.params["height"], 2), int(model_m.nobs))   # (i) print the slope and the number of men

# %%
# >> Result: 1306.86 7896. Among men, one more inch of height is associated with $1306.86 more annual earnings. There are 7,896 men in the sample.

# %%
print(round(male["height"].mean(), 2), round(male["earnings"].mean(), 2))   # average height and average earnings of men

# %%
# >> Result: 70.08 inches and 48,459.75 dollars: the average man.

# %%
print(round(model_m.params["Intercept"] + model_m.params["height"] * male["height"].mean(), 2))   
# predicted earnings of a man with the AVERAGE height: b0 + b1 x (average height)

# %%
print(round(model_m.params["Intercept"] + model_m.params["height"] * (male["height"].mean() + 1), 2))   
# predicted earnings of a man who is 1 inch taller than the average man: b0 + b1 x (average height + 1)

# %%
# >> Result: 48,459.75, exactly the average earnings of men. (An OLS line always passes through the point of the averages.)
# >> Part (ii): a man who is 1 inch taller than the average man has predicted earnings of (average + b1),

# %%
# -------------------------------------------------------------------------------------
# QUESTION (h): IS HEIGHT UNCORRELATED WITH THE OTHER FACTORS THAT DETERMINE EARNINGS? IS E(u | Height) = 0 ?
# -------------------------------------------------------------------------------------

# %%
print(df.groupby("sex")[["height", "earnings"]].mean().round(2))   # average height and earnings separately for women (sex=0) and men (sex=1)

# %%
# >> Result: a small table (block form):
# >>          height   earnings
# >>   sex
# >>   0     64.49  45,621.00
# >>   1     70.08  48,459.75
# >> Men are taller AND earn more on average. So sex is one factor that is related to both height and earnings.

# %%
"""
 ANSWER to (h): it is NOT plausible that height is uncorrelated with the other determinants of earnings, so E(u | Height) = 0 probably FAILS.
Reason: the error term u contains everything else that affects earnings (sex, ability and skills, health and nutrition in childhood,
family background and education, type of job, ...), and many of these are related to height. Examples:
   - Sex: men are taller on average and (in this sample) earn more, so part of the "height effect" may really be a sex difference.
   - Ability / health / family background: taller people may on average have better childhood nutrition, health or family resources, which also raise earnings.
    (The paper behind this data set argues that height is related to cognitive ability.)
   - Jobs: some jobs with higher or lower pay may favor taller or shorter workers.
 Consequence: the OLS slope probably picks up these other factors too, so it is NOT a reliable estimate of the CAUSAL effect of height on earnings.
 The slope is better read as "taller workers earn more on average", not "growing taller would raise your earnings".
 """
