import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)


# Gender Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Distribution")
plt.savefig("gender_distribution.png")
plt.show()

# Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df["Age"], bins=15, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.savefig("age_distribution.png")
plt.show()

# Annual Income Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df["Annual Income (k$)"], bins=15, kde=True)
plt.title("Annual Income Distribution")
plt.savefig("income_distribution.png")
plt.show()

# Customer Segmentation using K-Means

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Apply K-Means
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

df["Cluster"] = kmeans.fit_predict(X)

# Display Customer Clusters
print("\nCustomer Segmentation Results:")
print(df[["CustomerID", "Annual Income (k$)",
          "Spending Score (1-100)", "Cluster"]].head(10))

# Visualize Clusters
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=80
)

plt.title("Customer Segmentation using K-Means")
plt.savefig("customer_segments.png")
plt.show()

# Save Results
df.to_csv("customer_segmentation_results.csv", index=False)

print("\nCustomer Segmentation Completed Successfully!")
