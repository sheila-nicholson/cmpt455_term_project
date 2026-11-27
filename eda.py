import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# target
# False    103054 --> 94459
# True       9359 --> 9351

# DHHGAGE age
pos_df = combined_df[combined_df['target'] == True]
neg_df = combined_df[combined_df['target'] == False]

# lets look at the distribution of data for some of the potentially important features
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

feature = 'DHHGAGE'
data1 = pos_df[feature]
data2 = neg_df[feature]

# number of bins calc plus mean and std dev
bins1 = np.arange(min(data1) - 0.5, max(data1) + 1.5, 1)
bins2 = np.arange(min(data2) - 0.5, max(data2) + 1.5, 1)
mean1 = np.mean(data1)
std1 = np.std(data1)
mean2 = np.mean(data2)
std2 = np.std(data2)

# First histogram (left)
axes[0].hist(data1, bins=bins1, edgecolor='black', alpha=0.7, rwidth=1.0)
# add red dotted line to indicate the mean of the population
axes[0].axvline(mean1, color='red', linestyle='--', linewidth=2)
axes[0].set_title("Dist. of Positive Class")
axes[0].set_xlabel("Value")
axes[0].set_ylabel("Frequency")
axes[0].text(
    0.05, 0.95,
    f"Mean: {mean1:.2f}\nStd Dev: {std1:.2f}",
    transform=axes[0].transAxes,
    ha='left',
    va='top',
    fontsize=11
)

# Second histogram (right)
axes[1].hist(data2, bins=bins2, edgecolor='black', alpha=0.7, rwidth=1.0)
# add red dotted line to indicate the mean of the population
axes[1].axvline(mean2, color='red', linestyle='--', linewidth=2)
axes[1].set_title("Dist. of Negative Class")
axes[1].set_xlabel("Value")
axes[1].set_ylabel("Frequency")
axes[1].text(
    0.05, 0.95,
    f"Mean: {mean2:.2f}\nStd Dev: {std2:.2f}",
    transform=axes[1].transAxes,
    ha='left',
    va='top',
    fontsize=11
)

# Overall figure title (optional)
# fig.suptitle("Distribution Comparison", fontsize=14)

# Adjust spacing
# plt.tight_layout()
plt.show()