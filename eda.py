"""
eda.py - Exploratory Data Analysis for the Dry Bean dataset.
Creates the class distribution chart, feature distributions and correlation heatmap
saved to the results/ folder.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save images without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "data/Dry_Bean_Dataset.xlsx"
RESULTS = "results"
os.makedirs(RESULTS, exist_ok=True)

df = pd.read_excel(DATA_PATH)
features = df.drop(columns="Class")

# 1. Class distribution bar chart
counts = df["Class"].value_counts()
plt.figure(figsize=(9, 5))
ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
for i, v in enumerate(counts.values):
    ax.text(i, v + 40, f"{v}", ha="center", fontsize=9)
plt.title("Class Distribution of Dry Bean Varieties")
plt.xlabel("Bean Class")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig(f"{RESULTS}/class_distribution.png", dpi=150)
plt.close()

# 2. Feature distributions (histograms, 4x4 grid)
fig, axes = plt.subplots(4, 4, figsize=(16, 13))
for ax, col in zip(axes.ravel(), features.columns):
    sns.histplot(features[col], bins=40, kde=True, ax=ax, color="steelblue")
    ax.set_title(col)
    ax.set_xlabel("")
plt.suptitle("Feature Distributions (all 16 features)", fontsize=16)
plt.tight_layout()
plt.savefig(f"{RESULTS}/feature_distributions.png", dpi=150)
plt.close()

# 3. Correlation heatmap
corr = features.corr()
plt.figure(figsize=(13, 11))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 7},
            linewidths=0.4, vmin=-1, vmax=1)
plt.title("Correlation Heatmap of the 16 Features")
plt.tight_layout()
plt.savefig(f"{RESULTS}/correlation_heatmap.png", dpi=150)
plt.close()

# 4. Feature statistics table saved as CSV
stats = features.describe().T.round(4)
stats.to_csv(f"{RESULTS}/feature_statistics.csv")

print("EDA charts saved to", RESULTS)
print("Highly correlated pairs (|r| > 0.95):")
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
for a in upper.columns:
    for b in upper.index:
        v = upper.loc[b, a]
        if pd.notna(v) and abs(v) > 0.95:
            print(f"  {b} vs {a}: r = {v:.3f}")
