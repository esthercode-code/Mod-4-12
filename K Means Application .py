import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_and_clean_data(file_path):
    """Loads dataset and performs basic preprocessing."""
    df = pd.read_csv(file_path)
    # Selecting relevant features: Spend, Frequency, and Rating
    features = ['Total_Spend', 'Frequency', 'Avg_Rating']
    data = df[features].dropna()
    return data


def run_kmeans(data, clusters=3):
    """Scales data and applies K-Means algorithm."""
    # Step 1: Scaling is mandatory for K-Means (distance-based)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Step 2: Initialize and fit model
    kmeans = KMeans(n_init=10, n_clusters=clusters, random_state=42)
    data['Cluster'] = kmeans.fit_predict(scaled_data)

    return data, kmeans


def visualize_clusters(data):
    """Generates a scatter plot of the clusters."""
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=data, x='Total_Spend', y='Frequency', hue='Cluster', palette='viridis')
    plt.title('NextTrend Retail: Customer Segmentation')
    plt.show()


if __name__ == "__main__":
    # Path to your AWS downloaded dataset
    path = "retail_data.csv"

    processed_data, model = run_kmeans(load_and_clean_data(path))
    print(processed_data.groupby('Cluster').mean())
    visualize_clusters(processed_data)