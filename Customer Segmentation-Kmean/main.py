import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# DATA GENERATIO
data, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)
df = pd.DataFrame(data, columns=['Feature_1', 'Feature_2'])

#FEATURE SCALING
# K-Means uses distance, so all features must be on the same scale
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

#THE ELBOW METHOD
# We try different numbers of clusters (K) to see which is best
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

#Visualize the Elbow
plt.figure(figsize=(10, 5))
plt.plot(range(1, 11), inertia, marker='o', color='purple')
plt.title('Step 1: Finding the Best K (Elbow Method)')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia (Error)')
plt.show()

#PHASE 4: RUNNING FINAL K-MEANS
# Looking at the elbow plot, 4 is usually the "elbow" for this data.
final_k = 4
kmeans = KMeans(n_clusters=final_k, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(scaled_data)

#VISUALIZING RESULTS
plt.figure(figsize=(10, 6))
# Plot the data points colored by their assigned cluster
plt.scatter(scaled_data[:, 0], scaled_data[:, 1], c=clusters, cmap='viridis', s=50)
# Plot the centroids (the "Mean" of each group)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            s=200, c='red', marker='X', label='Centroids')
plt.title(f'Step 2: Natural Groupings Found (K={final_k})')
plt.legend()
plt.show()
df.to_csv('my_lab_data.csv', index=False)