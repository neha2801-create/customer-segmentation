from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import numpy as np

def find_optimal_k(X, max_k=10):
    silhouette_scores = []
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        silhouette_scores.append(score)
    
    optimal_k = np.argmax(silhouette_scores) + 2
    return optimal_k, silhouette_scores

def perform_clustering(X, method='kmeans', n_clusters=None):
    if n_clusters is None:
        n_clusters, _ = find_optimal_k(X)
    
    if method == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42)
    else:
        model = AgglomerativeClustering(n_clusters=n_clusters)
    
    labels = model.fit_predict(X)
    return labels, model

def analyze_clusters(df, labels, features):
    df['cluster'] = labels
    cluster_analysis = df.groupby('cluster').agg({
        'age': 'mean',
        'income': 'mean',
        'spending_score': 'mean',
        'purchase_frequency': 'mean',
        'recency': 'mean'
    }).round(2)
    
    return cluster_analysis

if __name__ == "__main__":
    from preprocessing import process_customer_data
    df, X_scaled, features, _ = process_customer_data()
    labels, _ = perform_clustering(X_scaled)
    analysis = analyze_clusters(df, labels, features)
    print(analysis)