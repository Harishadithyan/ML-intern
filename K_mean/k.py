import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_customer_segmentation():
   
    file_path = 'Mall_Customers.csv'
   
    if not os.path.exists(file_path):
        print(f"Error: '{file_path}' not found.")
        print("Please download the file from the provided Kaggle link and place it in the working directory.")
        return

    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

   
    X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

  
    
    wcss = []
  
    for i in range(1, 11):

        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)

        wcss.append(kmeans.inertia_)
    
    print("--- Elbow Method Results ---")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
    plt.title('Elbow Method to Determine Optimal K ')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('WCSS (Inertia)')
    plt.xticks(range(1, 11))
    plt.grid(True)
    plt.show()

    optimal_k = 5
    print(f"💡 Based on the Elbow Method, we select the optimal K = {optimal_k}.")

  
    print(f"\n--- Applying K-means with K={optimal_k} ---")
    
    kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    data['Cluster'] = kmeans_final.fit_predict(X_scaled)
    print("\n--- Visualization of Customer Segments ---")

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='Annual Income (k$)', 
        y='Spending Score (1-100)', 
        hue='Cluster', 
        data=data, 
        palette='viridis', 
        s=100, 
        alpha=0.8,
        legend='full'
    )

    centers_scaled = kmeans_final.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)

    plt.scatter(
        centers_original[:, 0], 
        centers_original[:, 1], 
        marker='X', 
        s=300, 
        color='red', 
        label='Centroids'
    )
    
    plt.title(f'Customer Segments using K-Means (K={optimal_k})')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend(title='Customer Cluster')
    plt.grid(True)
    plt.show()
    print("\n## Analysis of Customer Segments (Mean Values)")
    segment_analysis = data.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean().round(2)
    print(segment_analysis)

    print("\n--- Segment Interpretation ---")
    print("Cluster 0: Average/Target Customers (Medium Income, Medium Spending)")
    print("Cluster 1: Cautious/Thrifty Customers (High Income, Low Spending)")
    print("Cluster 2: Standard Customers (Low Income, Low Spending)")
    print("Cluster 3: Core Target/VIP Customers (High Income, High Spending)")
    print("Cluster 4: High Activity/Low Income Customers (Low Income, High Spending)")

if __name__ == "__main__":
    perform_customer_segmentation()