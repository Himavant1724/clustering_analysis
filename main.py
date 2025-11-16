import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

class ClusteringAnalyzer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.data = None
        self.scaled_data = None

    def generate_customer_data(self, n_samples=500):
        """Generate synthetic customer data"""
        print("\n📊 Generating synthetic customer data...")

        np.random.seed(42)

        # Create 4 distinct customer segments
        segment1 = np.random.multivariate_normal(
            [25, 30000, 50, 5], 
            [[5, 100, 10, 1], [100, 10000, 100, 10], [10, 100, 20, 2], [1, 10, 2, 1]],
            n_samples // 4
        )

        segment2 = np.random.multivariate_normal(
            [45, 80000, 200, 20],
            [[8, 200, 20, 2], [200, 20000, 200, 20], [20, 200, 40, 4], [2, 20, 4, 2]],
            n_samples // 4
        )

        segment3 = np.random.multivariate_normal(
            [35, 50000, 100, 12],
            [[6, 150, 15, 1.5], [150, 15000, 150, 15], [15, 150, 30, 3], [1.5, 15, 3, 1.5]],
            n_samples // 4
        )

        segment4 = np.random.multivariate_normal(
            [60, 40000, 80, 8],
            [[10, 100, 10, 1], [100, 8000, 80, 8], [10, 80, 16, 1.6], [1, 8, 1.6, 0.8]],
            n_samples // 4
        )

        data = np.vstack([segment1, segment2, segment3, segment4])

        df = pd.DataFrame(data, columns=['age', 'income', 'spending_score', 'loyalty_years'])

        # Ensure non-negative values
        df = df.abs()

        print(f"✓ Generated {len(df)} customer records")
        print(f"✓ Features: {', '.join(df.columns)}")

        return df

    def preprocess_data(self, df):
        """Scale and prepare data"""
        print("\n🔧 Preprocessing data...")
        self.data = df
        self.scaled_data = self.scaler.fit_transform(df)
        print("✓ Data normalized using StandardScaler")

        return self.scaled_data

    def elbow_method(self, max_k=10):
        """Determine optimal number of clusters using elbow method"""
        print(f"\n📊 Running elbow method (K=1 to {max_k})...")

        inertias = []
        silhouette_scores = []
        K = range(2, max_k + 1)

        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.scaled_data)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.scaled_data, kmeans.labels_))

        # Plot elbow curve
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(K, inertias, 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of Clusters (K)')
        axes[0].set_ylabel('Inertia')
        axes[0].set_title('Elbow Method', fontsize=12, fontweight='bold')
        axes[0].grid(alpha=0.3)

        axes[1].plot(K, silhouette_scores, 'go-', linewidth=2, markersize=8)
        axes[1].set_xlabel('Number of Clusters (K)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Analysis', fontsize=12, fontweight='bold')
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('elbow_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Elbow analysis saved")
        plt.show()

        return silhouette_scores

    def kmeans_clustering(self, n_clusters=4):
        """Perform K-Means clustering"""
        print(f"\n🎯 Performing K-Means clustering (K={n_clusters})...")

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(self.scaled_data)

        silhouette = silhouette_score(self.scaled_data, labels)
        db_score = davies_bouldin_score(self.scaled_data, labels)

        print(f"✓ Silhouette Score: {silhouette:.3f}")
        print(f"✓ Davies-Bouldin Score: {db_score:.3f}")

        return labels

    def dbscan_clustering(self, eps=0.5, min_samples=5):
        """Perform DBSCAN clustering"""
        print(f"\n🎯 Performing DBSCAN clustering (eps={eps}, min_samples={min_samples})...")

        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(self.scaled_data)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        print(f"✓ Number of clusters: {n_clusters}")
        print(f"✓ Number of noise points: {n_noise}")

        if n_clusters > 1:
            silhouette = silhouette_score(self.scaled_data[labels != -1], labels[labels != -1])
            print(f"✓ Silhouette Score: {silhouette:.3f}")

        return labels

    def hierarchical_clustering(self, n_clusters=4):
        """Perform Hierarchical clustering"""
        print(f"\n🎯 Performing Hierarchical clustering (n_clusters={n_clusters})...")

        hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
        labels = hierarchical.fit_predict(self.scaled_data)

        silhouette = silhouette_score(self.scaled_data, labels)
        db_score = davies_bouldin_score(self.scaled_data, labels)

        print(f"✓ Silhouette Score: {silhouette:.3f}")
        print(f"✓ Davies-Bouldin Score: {db_score:.3f}")

        return labels

    def plot_dendrogram(self):
        """Plot hierarchical clustering dendrogram"""
        print("\n🌳 Creating dendrogram...")

        # Use subset for clarity
        subset_size = min(100, len(self.scaled_data))
        subset_indices = np.random.choice(len(self.scaled_data), subset_size, replace=False)
        subset_data = self.scaled_data[subset_indices]

        linkage_matrix = linkage(subset_data, method='ward')

        plt.figure(figsize=(12, 6))
        dendrogram(linkage_matrix, truncate_mode='lastp', p=20)
        plt.title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
        plt.xlabel('Cluster Size')
        plt.ylabel('Distance')
        plt.tight_layout()
        plt.savefig('dendrogram.png', dpi=300, bbox_inches='tight')
        print("✓ Dendrogram saved")
        plt.show()

    def visualize_clusters(self, kmeans_labels, dbscan_labels, hierarchical_labels):
        """Visualize clusters using PCA and t-SNE"""
        print("\n📈 Visualizing clusters...")

        # PCA for 2D visualization
        pca = PCA(n_components=2, random_state=42)
        data_pca = pca.fit_transform(self.scaled_data)

        fig, axes = plt.subplots(2, 2, figsize=(16, 14))

        # K-Means
        scatter1 = axes[0, 0].scatter(data_pca[:, 0], data_pca[:, 1], 
                                      c=kmeans_labels, cmap='viridis', alpha=0.6, s=50)
        axes[0, 0].set_title('K-Means Clustering (PCA)', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.colorbar(scatter1, ax=axes[0, 0], label='Cluster')

        # DBSCAN
        scatter2 = axes[0, 1].scatter(data_pca[:, 0], data_pca[:, 1],
                                      c=dbscan_labels, cmap='plasma', alpha=0.6, s=50)
        axes[0, 1].set_title('DBSCAN Clustering (PCA)', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        axes[0, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.colorbar(scatter2, ax=axes[0, 1], label='Cluster')

        # Hierarchical
        scatter3 = axes[1, 0].scatter(data_pca[:, 0], data_pca[:, 1],
                                      c=hierarchical_labels, cmap='coolwarm', alpha=0.6, s=50)
        axes[1, 0].set_title('Hierarchical Clustering (PCA)', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        axes[1, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        plt.colorbar(scatter3, ax=axes[1, 0], label='Cluster')

        # t-SNE visualization
        print("  Computing t-SNE embedding...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        data_tsne = tsne.fit_transform(self.scaled_data)

        scatter4 = axes[1, 1].scatter(data_tsne[:, 0], data_tsne[:, 1],
                                      c=kmeans_labels, cmap='viridis', alpha=0.6, s=50)
        axes[1, 1].set_title('K-Means Clustering (t-SNE)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('t-SNE 1')
        axes[1, 1].set_ylabel('t-SNE 2')
        plt.colorbar(scatter4, ax=axes[1, 1], label='Cluster')

        plt.tight_layout()
        plt.savefig('cluster_visualizations.png', dpi=300, bbox_inches='tight')
        print("✓ Cluster visualizations saved")
        plt.show()

    def run_pipeline(self):
        """Execute clustering pipeline"""
        print("\n" + "="*60)
        print("Clustering Analysis Pipeline")
        print("="*60)

        # Generate data
        df = self.generate_customer_data(500)

        # Preprocess
        self.preprocess_data(df)

        # Elbow analysis
        self.elbow_method(max_k=10)

        # Clustering
        kmeans_labels = self.kmeans_clustering(n_clusters=4)
        dbscan_labels = self.dbscan_clustering(eps=0.8, min_samples=10)
        hierarchical_labels = self.hierarchical_clustering(n_clusters=4)

        # Dendrogram
        self.plot_dendrogram()

        # Visualize
        self.visualize_clusters(kmeans_labels, dbscan_labels, hierarchical_labels)

        # Save results
        results_df = df.copy()
        results_df['kmeans_cluster'] = kmeans_labels
        results_df['dbscan_cluster'] = dbscan_labels
        results_df['hierarchical_cluster'] = hierarchical_labels
        results_df.to_csv('clustering_results.csv', index=False)
        print("\n✓ Results saved to 'clustering_results.csv'")

        # Cluster statistics
        print("\n" + "="*60)
        print("Cluster Statistics (K-Means)")
        print("="*60)
        cluster_stats = results_df.groupby('kmeans_cluster')[df.columns].mean()
        print(cluster_stats.to_string())
        cluster_stats.to_csv('cluster_statistics.csv')
        print("\n✓ Cluster statistics saved")

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    analyzer = ClusteringAnalyzer()
    analyzer.run_pipeline()
