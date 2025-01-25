import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_elbow_curve(k_range, scores):
    fig = px.line(x=list(range(2, len(scores) + 2)), y=scores,
                  title='Silhouette Score vs Number of Clusters',
                  labels={'x': 'Number of Clusters', 'y': 'Silhouette Score'})
    return fig

def plot_clusters_3d(df, features):
    fig = px.scatter_3d(df, 
                        x=features[0], 
                        y=features[1], 
                        z=features[2],
                        color='cluster',
                        title='Customer Segments 3D Visualization')
    return fig

def plot_cluster_profiles(cluster_analysis):
    # Normalize metrics for radar chart
    metrics = ['spending_score', 'purchase_frequency', 'recency']
    normalized = cluster_analysis[metrics].apply(lambda x: (x - x.min()) / (x.max() - x.min()))
    
    fig = go.Figure()
    for cluster in normalized.index:
        fig.add_trace(go.Scatterpolar(
            r=normalized.loc[cluster],
            theta=metrics,
            name=f'Cluster {cluster}'
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title='Cluster Profiles'
    )
    return fig

if __name__ == "__main__":
    from preprocessing import process_customer_data
    from clustering import perform_clustering, analyze_clusters, find_optimal_k
    
    df, X_scaled, features, _ = process_customer_data()
    optimal_k, scores = find_optimal_k(X_scaled)
    labels, _ = perform_clustering(X_scaled, n_clusters=optimal_k)
    df['cluster'] = labels
    
    analysis = analyze_clusters(df, labels, features)
    plot_clusters_3d(df, features).show()
    plot_cluster_profiles(analysis).show()