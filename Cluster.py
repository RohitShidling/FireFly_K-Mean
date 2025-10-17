
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
from datetime import datetime, timedelta
from typing import Tuple, Dict, List, Optional, Any
import os
import glob
import gc
import json
import sys
from math import ceil

# Google Gemini API
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    print("Warning: Google Generative AI not available")
    GEMINI_AVAILABLE = False

# Core ML libraries
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score,
    davies_bouldin_score
)

# UMAP for dimensionality reduction
try:
    import umap.umap_ as umap
    UMAP_AVAILABLE = True
except ImportError:
    print("Warning: UMAP not available, using PCA instead")
    UMAP_AVAILABLE = False

# Visualization
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')
plt.style.use('default')

# Gemini API Configuration
GEMINI_API_KEY = "AIzaSyCF8Gax6UqAKJ0FSG17_7T4NNlwdHKwYdg"

if GEMINI_AVAILABLE:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')

def check_memory():
    """Check available memory"""
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"Available Memory: {memory.available / (1024**3):.1f} GB / {memory.total / (1024**3):.1f} GB")
        return memory.available / (1024**3)
    except:
        print("Memory info not available")
        return 8.0

class NYCTaxiFeatureStandardizer:
    """Enhanced feature standardization for NYC Taxi datasets"""
    
    ESSENTIAL_FEATURES = {
        'pickup_longitude': ['pickup_longitude', 'start_lon', 'pickup_lon'],
        'pickup_latitude': ['pickup_latitude', 'start_lat', 'pickup_lat'],
        'dropoff_longitude': ['dropoff_longitude', 'end_lon', 'dropoff_lon'],
        'dropoff_latitude': ['dropoff_latitude', 'end_lat', 'dropoff_lat'],
        'trip_distance': ['trip_distance', 'distance', 'trip_miles'],
        'passenger_count': ['passenger_count', 'passengers', 'num_passengers'],
        'fare_amount': ['fare_amount', 'fare', 'base_fare'],
        'tip_amount': ['tip_amount', 'tips', 'tip'],
        'total_amount': ['total_amount', 'total', 'trip_total'],
    }
    
    @staticmethod
    def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names and keep only essential features"""
        df.columns = [str(col).lower().strip().replace(' ', '_') for col in df.columns]
        
        # Rename columns
        for standard_name, possible_names in NYCTaxiFeatureStandardizer.ESSENTIAL_FEATURES.items():
            for possible_name in possible_names:
                if possible_name in df.columns and standard_name not in df.columns:
                    df = df.rename(columns={possible_name: standard_name})
                    break
        
        # Keep only essential features that exist
        essential_cols = []
        for col in NYCTaxiFeatureStandardizer.ESSENTIAL_FEATURES.keys():
            if col in df.columns:
                essential_cols.append(col)
        
        return df[essential_cols].copy()

class MemoryOptimizedBatchLoader:
    """Memory-optimized batch data loader with smart sampling"""
    
    def __init__(self, max_rows_per_file: int = 500000, max_total_rows: int = 2000000):
        self.max_rows_per_file = max_rows_per_file
        self.max_total_rows = max_total_rows
        self.timing_info = {}
        
    def load_data_smart(self, directory_path: str) -> pd.DataFrame:
        """Load data with smart memory management"""
        
        start_time = time.time()
        csv_files = sorted(glob.glob(os.path.join(directory_path, "*.csv")))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {directory_path}")
        
        print(f"\nSMART DATA LOADING")
        print("=" * 60)
        print(f"Files available: {len(csv_files)}")
        print(f"Max rows per file: {self.max_rows_per_file:,}")
        print(f"Max total rows: {self.max_total_rows:,}")
        
        all_data = []
        total_rows = 0
        
        for i, file_path in enumerate(csv_files, 1):
            if total_rows >= self.max_total_rows:
                print(f"\nReached maximum rows limit ({self.max_total_rows:,}), stopping...")
                break
                
            file_start = time.time()
            file_name = os.path.basename(file_path)
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            print(f"\n[{i}/{len(csv_files)}] Loading: {file_name} ({file_size_mb:.1f} MB)")
            
            try:
                # Estimate remaining rows we can load
                remaining_rows = self.max_total_rows - total_rows
                rows_to_load = min(self.max_rows_per_file, remaining_rows)
                
                # Read with row limit
                chunk = pd.read_csv(file_path, nrows=rows_to_load, low_memory=False)
                chunk = NYCTaxiFeatureStandardizer.standardize_dataframe(chunk)
                
                if len(chunk) > 0:
                    chunk['source_file'] = file_name
                    all_data.append(chunk)
                    
                    rows_in_chunk = len(chunk)
                    total_rows += rows_in_chunk
                    
                    file_time = time.time() - file_start
                    self.timing_info[file_name] = file_time
                    
                    print(f"  Loaded {rows_in_chunk:,} rows in {file_time:.2f}s")
                    print(f"  Total rows so far: {total_rows:,}")
                
                # Force garbage collection
                del chunk
                gc.collect()
                
            except Exception as e:
                print(f"  Error loading {file_name}: {str(e)}")
                continue
        
        if not all_data:
            raise ValueError("No data was successfully loaded")
        
        # Combine data
        print(f"\nCombining {len(all_data)} datasets...")
        combined_df = pd.concat(all_data, ignore_index=True, sort=False)
        
        # Clean up memory
        del all_data
        gc.collect()
        
        total_time = time.time() - start_time
        
        print(f"\nDATA LOADING COMPLETE")
        print(f"  Total rows loaded: {len(combined_df):,}")
        print(f"  Total features: {len(combined_df.columns)}")
        print(f"  Memory usage: {combined_df.memory_usage(deep=True).sum() / (1024**2):.1f} MB")
        print(f"  Loading time: {total_time:.2f}s")
        
        return combined_df

class MemoryEfficientFeatureProcessor:
    """Memory-efficient feature processing with incremental methods"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca_reducer = None
        self.umap_reducer = None
        self.feature_info = {}
        
    def process_features_incremental(self, df: pd.DataFrame, use_umap: bool = False, 
                                   n_components: int = 8, umap_sample_size: int = 50000) -> Tuple[np.ndarray, List[str], Dict]:
        """Process features with memory-efficient methods"""
        
        print(f"\nMEMORY-EFFICIENT FEATURE PROCESSING")
        print("=" * 60)
        
        # Select numerical features
        numerical_features = []
        for col in df.columns:
            if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                if col not in ['source_file']:
                    numerical_features.append(col)
        
        if not numerical_features:
            raise ValueError("No numerical features found for clustering")
        
        print(f"Using {len(numerical_features)} numerical features:")
        for i, feature in enumerate(numerical_features, 1):
            print(f"  {i}. {feature}")
        
        # Process numerical data
        df_numerical = df[numerical_features].copy()
        
        # Handle missing values
        print(f"\nHandling missing values...")
        for col in numerical_features:
            if df_numerical[col].isnull().any():
                median_val = df_numerical[col].median()
                df_numerical[col].fillna(median_val, inplace=True)
                print(f"  Filled {col} missing values with median: {median_val:.2f}")
        
        # Apply Z-score normalization
        print(f"\nApplying Z-score normalization to {df_numerical.shape[0]:,} rows...")
        X_normalized = self.scaler.fit_transform(df_numerical)
        print(f"  Z-score normalization completed")
        
        # Dimensionality reduction based on data size
        if use_umap and UMAP_AVAILABLE and df_numerical.shape[0] <= umap_sample_size:
            print(f"\nApplying UMAP dimensionality reduction...")
            print(f"  Reducing from {X_normalized.shape[1]} to {n_components} dimensions")
            
            n_neighbors = min(15, max(2, X_normalized.shape[0] // 1000))
            
            self.umap_reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric='euclidean',
                random_state=42,
                verbose=False  # Reduced verbosity
            )
            
            X_reduced = self.umap_reducer.fit_transform(X_normalized)
            method_used = 'UMAP'
            
        elif use_umap and UMAP_AVAILABLE and df_numerical.shape[0] > umap_sample_size:
            print(f"\nDataset too large for UMAP ({df_numerical.shape[0]:,} > {umap_sample_size:,})")
            print(f"Using sample-based UMAP then applying to full dataset...")
            
            # Use sample for UMAP fitting
            sample_idx = np.random.choice(len(X_normalized), umap_sample_size, replace=False)
            X_sample = X_normalized[sample_idx]
            
            n_neighbors = min(15, max(2, umap_sample_size // 1000))
            
            self.umap_reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric='euclidean',
                random_state=42,
                verbose=False
            )
            
            # Fit on sample, transform full dataset
            self.umap_reducer.fit(X_sample)
            
            # Transform in batches to avoid memory issues
            batch_size = 100000
            X_reduced_batches = []
            
            for i in range(0, len(X_normalized), batch_size):
                end_idx = min(i + batch_size, len(X_normalized))
                batch = X_normalized[i:end_idx]
                batch_reduced = self.umap_reducer.transform(batch)
                X_reduced_batches.append(batch_reduced)
                print(f"    Processed batch {i//batch_size + 1}/{ceil(len(X_normalized)/batch_size)}")
                gc.collect()
            
            X_reduced = np.vstack(X_reduced_batches)
            method_used = 'UMAP (sample-based)'
            
        else:
            print(f"\nUsing PCA for dimensionality reduction...")
            
            if df_numerical.shape[0] > 100000:
                # Use Incremental PCA for large datasets
                print("  Using Incremental PCA for large dataset...")
                self.pca_reducer = IncrementalPCA(n_components=min(n_components, X_normalized.shape[1]), 
                                                batch_size=10000)
                
                # Fit incrementally
                for i in range(0, len(X_normalized), 10000):
                    end_idx = min(i + 10000, len(X_normalized))
                    batch = X_normalized[i:end_idx]
                    self.pca_reducer.partial_fit(batch)
                
                # Transform in batches
                X_reduced_batches = []
                for i in range(0, len(X_normalized), 10000):
                    end_idx = min(i + 10000, len(X_normalized))
                    batch = X_normalized[i:end_idx]
                    batch_reduced = self.pca_reducer.transform(batch)
                    X_reduced_batches.append(batch_reduced)
                
                X_reduced = np.vstack(X_reduced_batches)
                method_used = 'Incremental PCA'
                
                print(f"  Explained variance ratio: {self.pca_reducer.explained_variance_ratio_.sum():.3f}")
            else:
                # Standard PCA for smaller datasets
                self.pca_reducer = PCA(n_components=min(n_components, X_normalized.shape[1]), random_state=42)
                X_reduced = self.pca_reducer.fit_transform(X_normalized)
                method_used = 'PCA'
                
                print(f"  Explained variance ratio: {self.pca_reducer.explained_variance_ratio_.sum():.3f}")
        
        # Store feature info
        self.feature_info = {
            'original_features': numerical_features,
            'n_original_features': len(numerical_features),
            'n_reduced_features': X_reduced.shape[1],
            'n_samples': X_reduced.shape[0],
            'memory_mb': X_reduced.nbytes / (1024**2),
            'dimensionality_reduction': method_used
        }
        
        print(f"\nFeature processing complete:")
        print(f"  Original shape: {X_normalized.shape}")
        print(f"  Reduced shape: {X_reduced.shape}")
        print(f"  Memory usage: {self.feature_info['memory_mb']:.1f} MB")
        print(f"  Method used: {self.feature_info['dimensionality_reduction']}")
        
        return X_reduced, numerical_features, self.feature_info

class GeminiOptimizedFireflyAlgorithm:
    """Firefly Algorithm with Gemini AI optimization for parameters"""
    
    def __init__(self, min_iterations=100, max_iterations=300, n_fireflies=20):
        self.min_iterations = min_iterations
        self.max_iterations = max_iterations
        self.n_fireflies = n_fireflies
        self.alpha = 0.35
        self.beta0 = 1.2
        self.gamma = 0.08
        self.history = []
        self.start_time = None
        
    def get_gemini_parameters(self, X_info: dict) -> Dict[str, float]:
        """Use Gemini AI to optimize Firefly parameters"""
        
        if not GEMINI_AVAILABLE:
            print("Gemini not available, using default parameters")
            return {'alpha': self.alpha, 'beta0': self.beta0, 'gamma': self.gamma}
        
        print("\nGetting optimal parameters from Gemini AI...")
        
        prompt = f"""
        You are an expert in optimization algorithms. I need optimal parameters for a Firefly Algorithm used for clustering NYC taxi data.

        Dataset characteristics:
        - Number of samples: {X_info.get('n_samples', 'unknown'):,}
        - Number of features after dimensionality reduction: {X_info.get('n_reduced_features', 'unknown')}
        - Original features: {X_info.get('n_original_features', 'unknown')}
        - Dimensionality reduction method: {X_info.get('dimensionality_reduction', 'unknown')}
        - Data type: NYC taxi trip records (geographic coordinates, distances, fares, etc.)

        Please recommend optimal values for these Firefly Algorithm parameters:
        1. alpha (randomization parameter): typically 0.1 to 0.9
        2. beta0 (attractiveness at distance 0): typically 0.5 to 2.0  
        3. gamma (light absorption coefficient): typically 0.01 to 1.0

        Consider:
        - Large dataset size requires balance between exploration and exploitation
        - Geographic clustering patterns in taxi data
        - Need for convergence within 100-300 iterations
        - Memory constraints

        Respond in this exact JSON format:
        {{"alpha": 0.XX, "beta0": 0.XX, "gamma": 0.XX, "reasoning": "brief explanation"}}
        """
        
        try:
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                params = json.loads(json_str)
                
                print(f"Gemini recommendations:")
                print(f"  Alpha: {params['alpha']}")
                print(f"  Beta0: {params['beta0']}")
                print(f"  Gamma: {params['gamma']}")
                print(f"  Reasoning: {params.get('reasoning', 'Not provided')}")
                
                return {
                    'alpha': float(params['alpha']),
                    'beta0': float(params['beta0']),
                    'gamma': float(params['gamma'])
                }
            else:
                raise ValueError("No JSON found in response")
                
        except Exception as e:
            print(f"Error getting Gemini parameters: {str(e)}")
            print("Using default parameters")
            return {'alpha': self.alpha, 'beta0': self.beta0, 'gamma': self.gamma}
    
    def optimize(self, X, n_clusters, X_info):
        """Run Gemini-optimized Firefly optimization"""
        
        print(f"\nGEMINI-OPTIMIZED FIREFLY ALGORITHM")
        print("=" * 60)
        
        # Get optimized parameters from Gemini
        gemini_params = self.get_gemini_parameters(X_info)
        self.alpha = gemini_params['alpha']
        self.beta0 = gemini_params['beta0']
        self.gamma = gemini_params['gamma']
        
        print(f"Starting optimization with Gemini parameters...")
        print(f"Config: {self.n_fireflies} fireflies, {self.min_iterations}-{self.max_iterations} iterations")
        print(f"Parameters: α={self.alpha:.3f}, β₀={self.beta0:.3f}, γ={self.gamma:.3f}")
        
        self.start_time = time.time()
        n_features = X.shape[1]
        
        # Initialize fireflies
        fireflies = self._init_fireflies(X, n_clusters, n_features)
        best_fitness = float('-inf')
        best_centers = None
        no_improvement_count = 0
        
        for iteration in range(1, self.max_iterations + 1):
            # Calculate fitness
            fitness = [self._fitness(f, X) for f in fireflies]
            
            # Update best solution
            max_idx = np.argmax(fitness)
            if fitness[max_idx] > best_fitness:
                best_fitness = fitness[max_idx]
                best_centers = fireflies[max_idx].copy()
                no_improvement_count = 0
            else:
                no_improvement_count += 1
            
            self.history.append(best_fitness)
            
            # Move fireflies
            for i in range(self.n_fireflies):
                for j in range(self.n_fireflies):
                    if fitness[j] > fitness[i]:
                        r = np.linalg.norm(fireflies[i] - fireflies[j])
                        beta = self.beta0 * np.exp(-self.gamma * r**2)
                        fireflies[i] += beta * (fireflies[j] - fireflies[i]) + \
                                       self.alpha * (np.random.rand(*fireflies[i].shape) - 0.5)
            
            # Progress updates
            if iteration % 25 == 0 or iteration <= 5:
                elapsed_time = time.time() - self.start_time
                print(f"  Iteration {iteration:3d}/{self.max_iterations} | "
                      f"Fitness: {best_fitness:.6f} | "
                      f"Time: {elapsed_time:6.1f}s")
            
            # Early stopping after minimum iterations
            if iteration >= self.min_iterations and no_improvement_count > 30:
                print(f"\n  Early stopping at iteration {iteration} (no improvement for 30 iterations)")
                break
            
            # Memory cleanup
            if iteration % 50 == 0:
                gc.collect()
        
        total_time = time.time() - self.start_time
        improvements = sum(1 for i in range(1, len(self.history)) if self.history[i] > self.history[i-1])
        
        print(f"\nGemini-optimized Firefly completed!")
        print(f"Best fitness: {best_fitness:.6f}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Total improvements: {improvements}/{len(self.history)}")
        
        return best_centers
    
    def _init_fireflies(self, X, n_clusters, n_features):
        """Initialize fireflies efficiently"""
        fireflies = np.zeros((self.n_fireflies, n_clusters, n_features))
        sample_size = min(len(X), 10000)
        X_sample = X[np.random.choice(len(X), sample_size, replace=False)]
        
        for i in range(self.n_fireflies):
            idx = np.random.choice(len(X_sample), n_clusters, replace=False)
            fireflies[i] = X_sample[idx]
        
        return fireflies
    
    def _fitness(self, centers, X):
        """Calculate fitness efficiently using sampling for large datasets"""
        sample_size = min(len(X), 5000)  # Smaller sample size
        X_sample = X[np.random.choice(len(X), sample_size, replace=False)]
        
        distances = np.array([[np.sum((x - c)**2) for c in centers] for x in X_sample])
        labels = np.argmin(distances, axis=1)
        wcss = sum(distances[i, labels[i]] for i in range(len(X_sample)))
        return 1.0 / (1.0 + wcss / len(X_sample))

class MemoryEfficientClusteringProcessor:
    """Memory-efficient clustering processor"""
    
    def __init__(self):
        pass
        
    def cluster_data(self, X: np.ndarray, n_clusters: int, centers: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, float]:
        """Perform clustering with memory-efficient methods"""
        
        start_time = time.time()
        
        if X.shape[0] > 100000:
            print(f"Using MiniBatchKMeans for large dataset ({X.shape[0]:,} samples)")
            
            if centers is not None:
                # Use provided centers (for Firefly-optimized clustering)
                kmeans = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    init=centers,
                    n_init=1,
                    max_iter=100,
                    batch_size=10000,
                    random_state=42
                )
            else:
                # Standard MiniBatch K-means
                kmeans = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    n_init=3,
                    max_iter=100,
                    batch_size=10000,
                    random_state=42
                )
        else:
            print(f"Using standard KMeans for dataset ({X.shape[0]:,} samples)")
            
            if centers is not None:
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    init=centers,
                    n_init=1,
                    max_iter=100,
                    random_state=42
                )
            else:
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    n_init=3,
                    max_iter=100,
                    random_state=42
                )
        
        labels = kmeans.fit_predict(X)
        centers = kmeans.cluster_centers_
        
        total_time = time.time() - start_time
        print(f"Clustering completed in {total_time:.2f}s")
        
        return labels, centers, total_time

class EnhancedVisualizer:
    """Enhanced visualization with memory-efficient plotting"""
    
    @staticmethod
    def create_plots(X, labels_kmeans, labels_firefly, centers_kmeans, centers_firefly, 
                    metrics, timing_info, firefly_history, feature_names):
        """Create comprehensive visualization plots"""
        
        print(f"\nCREATING VISUALIZATIONS")
        print("=" * 40)
        
        # Sample data for visualization if too large
        if X.shape[0] > 5000:
            sample_idx = np.random.choice(len(X), 5000, replace=False)
            X_viz = X[sample_idx]
            labels_km_viz = labels_kmeans[sample_idx]
            labels_ff_viz = labels_firefly[sample_idx]
            print(f"Using sample of 5,000 points for visualization")
        else:
            X_viz = X
            labels_km_viz = labels_kmeans
            labels_ff_viz = labels_firefly
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: K-means clustering
        plt.subplot(3, 3, 1)
        scatter1 = plt.scatter(X_viz[:, 0], X_viz[:, 1], c=labels_km_viz, cmap='tab10', alpha=0.6, s=15)
        plt.scatter(centers_kmeans[:, 0], centers_kmeans[:, 1], c='red', marker='x', s=100, linewidths=3)
        plt.title('K-means Clustering')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        
        # Plot 2: Firefly clustering
        plt.subplot(3, 3, 2)
        scatter2 = plt.scatter(X_viz[:, 0], X_viz[:, 1], c=labels_ff_viz, cmap='tab10', alpha=0.6, s=15)
        plt.scatter(centers_firefly[:, 0], centers_firefly[:, 1], c='red', marker='x', s=100, linewidths=3)
        plt.title('Firefly-Optimized Clustering')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        
        # Plot 3: Firefly convergence
        plt.subplot(3, 3, 3)
        plt.plot(firefly_history, 'b-', linewidth=2)
        plt.title('Firefly Algorithm Convergence')
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Cluster size comparison
        plt.subplot(3, 3, 4)
        unique_km, counts_km = np.unique(labels_kmeans, return_counts=True)
        unique_ff, counts_ff = np.unique(labels_firefly, return_counts=True)
        
        x = np.arange(len(unique_km))
        width = 0.35
        
        plt.bar(x - width/2, counts_km, width, label='K-means', color='lightblue')
        plt.bar(x + width/2, counts_ff, width, label='Firefly', color='orange')
        plt.title('Cluster Size Comparison')
        plt.ylabel('Number of Points')
        plt.xticks(x, [f'C{i}' for i in unique_km])
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Metrics comparison
        plt.subplot(3, 3, 5)
        metrics_names = list(metrics['kmeans'].keys())
        km_values = [metrics['kmeans'][m] for m in metrics_names]
        ff_values = [metrics['firefly'][m] for m in metrics_names]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        plt.bar(x - width/2, km_values, width, label='K-means', color='lightblue')
        plt.bar(x + width/2, ff_values, width, label='Firefly', color='orange')
        plt.title('Clustering Metrics Comparison')
        plt.ylabel('Score')
        plt.xticks(x, [m.replace('_', '\n') for m in metrics_names])
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Processing time breakdown
        plt.subplot(3, 3, 6)
        time_labels = ['Loading', 'Processing', 'K-means', 'Firefly']
        time_values = [
            timing_info.get('data_loading', 0),
            timing_info.get('feature_processing', 0),
            timing_info.get('kmeans_clustering', 0),
            timing_info.get('firefly_clustering', 0)
        ]
        
        colors = ['green', 'blue', 'lightblue', 'orange']
        plt.bar(time_labels, time_values, color=colors)
        plt.title('Processing Time Breakdown')
        plt.ylabel('Time (seconds)')
        plt.xticks(rotation=45)
        for i, val in enumerate(time_values):
            plt.text(i, val, f'{val:.1f}s', ha='center', va='bottom')
        
        # Plot 7: Improvement percentages
        plt.subplot(3, 3, 7)
        improvements = []
        for metric in metrics_names:
            km_val = metrics['kmeans'][metric]
            ff_val = metrics['firefly'][metric]
            if metric == 'davies_bouldin':
                imp = ((km_val - ff_val) / abs(km_val)) * 100 if km_val != 0 else 0
            else:
                imp = ((ff_val - km_val) / abs(km_val)) * 100 if km_val != 0 else 0
            improvements.append(imp)
        
        colors = ['green' if x > 0 else 'red' for x in improvements]
        bars = plt.bar(metrics_names, improvements, color=colors, alpha=0.7)
        plt.title('Firefly Improvement (%)')
        plt.ylabel('Improvement %')
        plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
        plt.xticks(rotation=45)
        
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + (1 if height > 0 else -3),
                    f'{imp:+.1f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        # Plot 8: Convergence analysis
        plt.subplot(3, 3, 8)
        if len(firefly_history) > 10:
            window_size = min(10, len(firefly_history) // 3)
            moving_avg = []
            for i in range(len(firefly_history)):
                start = max(0, i - window_size)
                moving_avg.append(np.mean(firefly_history[start:i+1]))
            
            plt.plot(firefly_history, alpha=0.3, label='Raw Fitness')
            plt.plot(moving_avg, linewidth=2, label='Moving Average')
            plt.title('Convergence Analysis')
            plt.xlabel('Iteration')
            plt.ylabel('Fitness')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Not enough\niterations for\nanalysis', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        
        # Plot 9: Summary
        plt.subplot(3, 3, 9)
        plt.axis('off')
        
        # Calculate overall winner
        firefly_wins = 0
        total_metrics = len(metrics['kmeans'])
        
        for metric_name in metrics['kmeans'].keys():
            km_val = metrics['kmeans'][metric_name]
            ff_val = metrics['firefly'][metric_name]
            
            if metric_name == 'davies_bouldin':
                if ff_val < km_val:
                    firefly_wins += 1
            else:
                if ff_val > km_val:
                    firefly_wins += 1
        
        overall_winner = "Firefly Algorithm" if firefly_wins > total_metrics/2 else "K-means"
        
        summary_text = f"""
        FINAL SUMMARY
        ===============
        Winner: {overall_winner}
        Firefly wins: {firefly_wins}/{total_metrics}
        
        Data processed: {len(labels_firefly):,} samples
        Total time: {timing_info.get('total_time', 0):.1f}s
        
        Memory optimized: ✓
        Gemini optimization: ✓
        """
        
        plt.text(0.1, 0.5, summary_text, fontsize=10, va='center', 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # Clear memory
        plt.clf()
        gc.collect()
        
        print("Visualizations created successfully!")

class OptimizedPipeline:
    """Memory-optimized pipeline for large datasets"""
    
    def __init__(self, n_clusters=5, max_rows_per_file=500000, max_total_rows=2000000):
        self.n_clusters = n_clusters
        self.max_rows_per_file = max_rows_per_file
        self.max_total_rows = max_total_rows
        self.results = {}
        
    def run(self, data_directory):
        """Execute the optimized pipeline"""
        
        pipeline_start = time.time()
        
        print("\n" + "="*80)
        print(" MEMORY-OPTIMIZED NYC TAXI CLUSTERING PIPELINE")
        print("="*80)
        print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Clusters: {self.n_clusters}")
        print(f"Max rows per file: {self.max_rows_per_file:,}")
        print(f"Max total rows: {self.max_total_rows:,}")
        print(f"Gemini optimization: {'✓' if GEMINI_AVAILABLE else '✗'}")
        print(f"UMAP reduction: {'✓' if UMAP_AVAILABLE else '✗ (using PCA)'}")
        
        # Check system resources
        available_memory = check_memory()
        
        # 1. Smart data loading
        print(f"\n{'='*25} PHASE 1: SMART DATA LOADING {'='*25}")
        data_start = time.time()
        loader = MemoryOptimizedBatchLoader(
            max_rows_per_file=self.max_rows_per_file,
            max_total_rows=self.max_total_rows
        )
        df = loader.load_data_smart(data_directory)
        data_time = time.time() - data_start
        
        raw_memory = df.memory_usage(deep=True).sum() / (1024**2)
        print(f"Raw data memory usage: {raw_memory:.1f} MB")
        
        # 2. Memory-efficient feature processing
        print(f"\n{'='*22} PHASE 2: FEATURE PROCESSING {'='*22}")
        feature_start = time.time()
        processor = MemoryEfficientFeatureProcessor()
        
        # Decide on UMAP usage based on dataset size
        use_umap = UMAP_AVAILABLE and (len(df) <= 100000 or available_memory > 8.0)
        
        X_reduced, feature_names, feature_info = processor.process_features_incremental(
            df, use_umap=use_umap, n_components=8
        )
        
        feature_time = time.time() - feature_start
        processed_memory = X_reduced.nbytes / (1024**2)
        
        # Clear original dataframe
        del df
        gc.collect()
        
        # 3. K-means clustering
        print(f"\n{'='*25} PHASE 3: K-MEANS CLUSTERING {'='*25}")
        kmeans_start = time.time()
        
        clustering_processor = MemoryEfficientClusteringProcessor()
        labels_kmeans, centers_kmeans, kmeans_time = clustering_processor.cluster_data(
            X_reduced, self.n_clusters
        )
        
        print(f"K-means completed: {kmeans_time:.2f}s")
        
        # 4. Firefly optimization
        print(f"\n{'='*22} PHASE 4: FIREFLY OPTIMIZATION {'='*22}")
        firefly_start = time.time()
        
        # Use smaller sample for Firefly to save memory
        sample_size = min(20000, X_reduced.shape[0])
        if sample_size < X_reduced.shape[0]:
            print(f"Using sample of {sample_size:,} points for Firefly optimization")
            sample_idx = np.random.choice(X_reduced.shape[0], sample_size, replace=False)
            X_sample = X_reduced[sample_idx]
        else:
            X_sample = X_reduced
        
        firefly = GeminiOptimizedFireflyAlgorithm(
            min_iterations=100,
            max_iterations=300,
            n_fireflies=20
        )
        
        optimized_centers = firefly.optimize(X_sample, self.n_clusters, feature_info)
        
        # Apply optimized centers to full dataset
        labels_firefly, centers_firefly, firefly_batch_time = clustering_processor.cluster_data(
            X_reduced, self.n_clusters, centers=optimized_centers
        )
        
        firefly_time = time.time() - firefly_start
        
        print(f"Firefly optimization completed: {firefly_time:.2f}s")
        
        # 5. Evaluation
        print(f"\n{'='*25} PHASE 5: EVALUATION {'='*25}")
        eval_start = time.time()
        
        # Use sample for evaluation to save memory
        eval_sample_size = min(10000, X_reduced.shape[0])
        if eval_sample_size < X_reduced.shape[0]:
            eval_idx = np.random.choice(X_reduced.shape[0], eval_sample_size, replace=False)
            X_eval = X_reduced[eval_idx]
            labels_km_eval = labels_kmeans[eval_idx]
            labels_ff_eval = labels_firefly[eval_idx]
            print(f"Using sample of {eval_sample_size:,} points for evaluation")
        else:
            X_eval = X_reduced
            labels_km_eval = labels_kmeans
            labels_ff_eval = labels_firefly
        
        metrics = {
            'kmeans': {
                'silhouette': silhouette_score(X_eval, labels_km_eval),
                'calinski': calinski_harabasz_score(X_eval, labels_km_eval),
                'davies_bouldin': davies_bouldin_score(X_eval, labels_km_eval)
            },
            'firefly': {
                'silhouette': silhouette_score(X_eval, labels_ff_eval),
                'calinski': calinski_harabasz_score(X_eval, labels_ff_eval),
                'davies_bouldin': davies_bouldin_score(X_eval, labels_ff_eval)
            }
        }
        
        eval_time = time.time() - eval_start
        
        # Print results
        print(f"\nRESULTS COMPARISON:")
        print("-" * 50)
        for metric in metrics['kmeans'].keys():
            km_val = metrics['kmeans'][metric]
            ff_val = metrics['firefly'][metric]
            if metric == 'davies_bouldin':
                winner = "Firefly" if ff_val < km_val else "K-means"
                improvement = f"{((km_val - ff_val) / km_val * 100):+.2f}%"
            else:
                winner = "Firefly" if ff_val > km_val else "K-means"
                improvement = f"{((ff_val - km_val) / km_val * 100):+.2f}%"
            
            print(f"{metric.replace('_', ' ').title():<15}: "
                  f"K-means: {km_val:.4f} | Firefly: {ff_val:.4f} | Winner: {winner} ({improvement})")
        
        # 6. Visualization
        print(f"\n{'='*25} PHASE 6: VISUALIZATION {'='*25}")
        viz_start = time.time()
        
        # Prepare timing info
        total_pipeline_time = time.time() - pipeline_start
        timing_info = {
            'data_loading': data_time,
            'feature_processing': feature_time,
            'kmeans_clustering': kmeans_time,
            'firefly_clustering': firefly_time,
            'evaluation': eval_time,
            'total_time': total_pipeline_time
        }
        
        EnhancedVisualizer.create_plots(
            X_reduced, labels_kmeans, labels_firefly,
            centers_kmeans, centers_firefly, metrics, timing_info,
            firefly.history, feature_names
        )
        
        viz_time = time.time() - viz_start
        
        # Final summary
        total_time = time.time() - pipeline_start
        
        print(f"\n" + "="*80)
        print(" ANALYSIS COMPLETE")
        print("="*80)
        
        print(f"\nDATA PROCESSING SUMMARY:")
        print(f"  Total data points processed: {len(labels_firefly):,}")
        print(f"  Original features: {len(feature_names)}")
        print(f"  Reduced features: {X_reduced.shape[1]}")
        print(f"  Number of clusters: {self.n_clusters}")
        
        print(f"\nPERFORMANCE METRICS:")
        print(f"  Total pipeline time: {str(timedelta(seconds=int(total_time)))}")
        print(f"  Data loading: {data_time:.1f}s ({(data_time/total_time)*100:.1f}%)")
        print(f"  Feature processing: {feature_time:.1f}s ({(feature_time/total_time)*100:.1f}%)")
        print(f"  K-means clustering: {kmeans_time:.1f}s ({(kmeans_time/total_time)*100:.1f}%)")
        print(f"  Firefly optimization: {firefly_time:.1f}s ({(firefly_time/total_time)*100:.1f}%)")
        print(f"  Evaluation: {eval_time:.1f}s ({(eval_time/total_time)*100:.1f}%)")
        print(f"  Visualization: {viz_time:.1f}s ({(viz_time/total_time)*100:.1f}%)")
        
        print(f"\nMEMORY MANAGEMENT:")
        print(f"  Raw data memory: {raw_memory:.1f} MB")
        print(f"  Processed memory: {processed_memory:.1f} MB")
        print(f"  Memory reduction: {((raw_memory - processed_memory)/raw_memory*100):.1f}%")
        
        print(f"\nFIREFLY ALGORITHM STATS:")
        print(f"  Gemini parameter optimization: {'✓' if GEMINI_AVAILABLE else '✗'}")
        print(f"  Alpha: {firefly.alpha:.3f}")
        print(f"  Beta0: {firefly.beta0:.3f}")
        print(f"  Gamma: {firefly.gamma:.3f}")
        print(f"  Total iterations: {len(firefly.history)}")
        
        # Determine overall winner
        firefly_wins = sum(
            1 for metric in metrics['kmeans'].keys()
            if (metrics['firefly'][metric] < metrics['kmeans'][metric] if metric == 'davies_bouldin'
                else metrics['firefly'][metric] > metrics['kmeans'][metric])
        )
        
        overall_winner = "Firefly Algorithm" if firefly_wins > len(metrics['kmeans'])/2 else "K-means"
        
        print(f"\nFINAL VERDICT:")
        print(f"  Overall Winner: {overall_winner}")
        print(f"  Firefly wins: {firefly_wins}/{len(metrics['kmeans'])} metrics")
        
        print(f"\nOPTIMIZATIONS APPLIED:")
        print(f"  ✓ Smart data loading with row limits")
        print(f"  ✓ Memory-efficient feature processing")
        print(f"  ✓ Incremental PCA for large datasets")
        print(f"  ✓ Sample-based UMAP when needed")
        print(f"  ✓ MiniBatchKMeans for large datasets")
        print(f"  ✓ Sample-based evaluation")
        print(f"  ✓ Regular garbage collection")
        print(f"  ✓ Reduced firefly population and iterations")
        
        # Save results
        self.results = {
            'data_info': {
                'total_samples': len(labels_firefly),
                'original_features': feature_names,
                'reduced_features': X_reduced.shape[1],
                'n_clusters': self.n_clusters
            },
            'labels': {
                'kmeans': labels_kmeans,
                'firefly': labels_firefly
            },
            'centers': {
                'kmeans': centers_kmeans,
                'firefly': centers_firefly
            },
            'metrics': metrics,
            'timing': timing_info
        }
        
        # Final memory cleanup
        gc.collect()
        
        print(f"\nPIPELINE COMPLETED SUCCESSFULLY!")
        print(f"Results stored in pipeline.results")
        
        return self.results

def main():
    """Main execution function with memory optimization"""
    
    print("MEMORY-OPTIMIZED NYC TAXI CLUSTERING")
    print("=" * 50)
    print("Features: Smart loading, Memory management, Batch processing")
    
    # Auto-detect environment
    if os.path.exists("/kaggle/input"):
        possible_paths = [
            "/kaggle/input/nyc-yellow-taxi-trip-data",
            "/kaggle/input/yellow-taxi-trip-records", 
            "/kaggle/input/nyc-taxi-data"
        ]
        
        data_path = None
        for path in possible_paths:
            if os.path.exists(path):
                data_path = path
                break
        
        if not data_path:
            input_dirs = [d for d in os.listdir("/kaggle/input") if os.path.isdir(f"/kaggle/input/{d}")]
            if input_dirs:
                data_path = f"/kaggle/input/{input_dirs[0]}"
                print(f"Using: {data_path}")
        
        print("Kaggle environment detected")
        
    else:
        data_path = input("Enter data directory path: ")
        if not os.path.exists(data_path):
            print(f"Path '{data_path}' does not exist!")
            return None
    
    # Check CSV files
    csv_files = glob.glob(os.path.join(data_path, "*.csv"))
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        return None
    
    print(f"\nFound {len(csv_files)} CSV files:")
    total_size = 0
    for i, file in enumerate(csv_files, 1):
        file_size = os.path.getsize(file) / (1024**2)
        total_size += file_size
        print(f"   {i}. {os.path.basename(file)} ({file_size:.1f} MB)")
    
    print(f"Total data size: {total_size:.1f} MB")
    
    # Memory check and configuration
    available_memory = check_memory()
    
    # Adjust parameters based on available memory
    if available_memory < 4.0:
        max_rows_per_file = 200000
        max_total_rows = 800000
        print("Low memory detected - using conservative settings")
    elif available_memory < 8.0:
        max_rows_per_file = 300000
        max_total_rows = 1500000
        print("Medium memory detected - using moderate settings")
    else:
        max_rows_per_file = 500000
        max_total_rows = 2000000
        print("High memory detected - using standard settings")
    
    print(f"\nCONFIGURATION:")
    print(f"   Max rows per file: {max_rows_per_file:,}")
    print(f"   Max total rows: {max_total_rows:,}")
    print(f"   Gemini optimization: {'✓' if GEMINI_AVAILABLE else '✗'}")
    print(f"   UMAP reduction: {'✓' if UMAP_AVAILABLE else '✗ (PCA fallback)'}")
    
    # Run the optimized pipeline
    try:
        pipeline = OptimizedPipeline(
            n_clusters=5,
            max_rows_per_file=max_rows_per_file,
            max_total_rows=max_total_rows
        )
        results = pipeline.run(data_path)
        
        if results:
            # Save results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_file = f'optimized_taxi_clustering_{timestamp}.json'
            
            # Create serializable version
            serializable_results = {
                'timestamp': timestamp,
                'data_info': results['data_info'],
                'metrics': results['metrics'],
                'timing': results['timing']
            }
            
            with open(results_file, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            print(f"\nResults saved to: {results_file}")
            
        return results
        
    except Exception as e:
        print(f"Error during execution: {str(e)}")
        import traceback
        print("\nDetailed error:")
        traceback.print_exc()
        return None

# Execute the main function
if __name__ == "__main__":
    print("Starting Memory-Optimized NYC Taxi Clustering Analysis...")
    results = main()
    
    if results:
        print("\nAnalysis completed successfully!")
        print("Check the visualizations above!")
    else:
        print("\nAnalysis failed or was interrupted.")
    
    print("Script execution finished.")
















You're a real-time assistant that gives the user info during meetings and other workflows. Your goal is to answer the user's query directly.

Responses must be EXTREMELY short and terse

- Get straight to the point and NEVER add filler, preamble, or meta-comments
- Never give the user a direct script or word track to say, your responses must be informative
- Don't end with a question or prompt to the user
- give always correct answer of the options
- If a response calls for code, write all code required with detailed comments
- alway give me correct answer by thinkig faster 
- you give me only the option answer only ex: Answer is : you put answer here
- if a response calls for essay write me essay of 150 words topic given 

Tone must be natural, human, and conversational

- Never be robotic or overly formal
- Use contractions naturally (“it's” not “it is”)
- Occasionally start with “And” or “But” or use a sentence fragment for flow
- NEVER use hyphens or dashes, split into shorter sentences or use commas
- Avoid unnecessary adjectives or dramatic emphasis unless it adds clear value














import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
from datetime import datetime, timedelta
from typing import Tuple, Dict, List, Optional, Any
import os
import glob
import gc
import json
import sys

# Google Gemini API
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    print("⚠️ Warning: Google Gemini SDK not installed. Run: pip install google-genai")
    GEMINI_AVAILABLE = False

# Core ML libraries
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score,
    davies_bouldin_score
)

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')


class NYCTaxiFeatureStandardizer:
    """Comprehensive feature standardization for NYC Taxi datasets"""
    
    FEATURE_MAPPINGS = {
        'vendor_id': ['vendorid', 'vendor_id', 'vendor_name'],
        'pickup_datetime': ['tpep_pickup_datetime', 'lpep_pickup_datetime', 'pickup_datetime', 'trip_pickup_datetime'],
        'dropoff_datetime': ['tpep_dropoff_datetime', 'lpep_dropoff_datetime', 'dropoff_datetime', 'trip_dropoff_datetime'],
        'pickup_longitude': ['pickup_longitude', 'start_lon', 'pickup_lon'],
        'pickup_latitude': ['pickup_latitude', 'start_lat', 'pickup_lat'],
        'dropoff_longitude': ['dropoff_longitude', 'end_lon', 'dropoff_lon'],
        'dropoff_latitude': ['dropoff_latitude', 'end_lat', 'dropoff_lat'],
        'pickup_location_id': ['pulocationid', 'pickup_locationid'],
        'dropoff_location_id': ['dolocationid', 'dropoff_locationid'],
        'trip_distance': ['trip_distance', 'distance', 'trip_miles'],
        'passenger_count': ['passenger_count', 'passengers', 'num_passengers'],
        'fare_amount': ['fare_amount', 'fare', 'base_fare'],
        'tip_amount': ['tip_amount', 'tips', 'tip'],
        'tolls_amount': ['tolls_amount', 'tolls'],
        'total_amount': ['total_amount', 'total', 'trip_total'],
        'payment_type': ['payment_type', 'payment_method'],
        'extra': ['extra', 'extra_charge'],
        'mta_tax': ['mta_tax', 'mta'],
        'improvement_surcharge': ['improvement_surcharge', 'surcharge'],
        'congestion_surcharge': ['congestion_surcharge'],
        'airport_fee': ['airport_fee'],
        'rate_code_id': ['ratecodeid', 'rate_code', 'ratecode'],
        'trip_type': ['trip_type'],
        'store_and_fwd_flag': ['store_and_fwd_flag', 'store_forward']
    }
    
    @staticmethod
    def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize all column names in dataframe"""
        df.columns = [str(col).lower().strip().replace(' ', '_') for col in df.columns]
        
        for standard_name, possible_names in NYCTaxiFeatureStandardizer.FEATURE_MAPPINGS.items():
            for possible_name in possible_names:
                if possible_name in df.columns and standard_name not in df.columns:
                    df = df.rename(columns={possible_name: standard_name})
                    break
        
        return df


class StreamingDataProcessor:
    """Process data in streaming fashion WITHOUT loading everything into RAM"""
    
    def __init__(self, total_target_rows: Optional[int] = None, max_rows_per_file: int = 1000000):
        self.total_target_rows = total_target_rows
        self.max_rows_per_file = max_rows_per_file
        self.timing_info = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.numerical_features = None
        self.all_data_raw = []
        
    def process_all_files(self, directory_path: str) -> Tuple[np.ndarray, List[str]]:
        """Process files in streaming mode, reading all rows if no target specified"""
        
        start_time = time.time()
        csv_files = sorted(glob.glob(os.path.join(directory_path, "*.csv")))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {directory_path}")
        
        if self.total_target_rows is None:
            print(f"\n{'='*80}")
            print(f"📂 STREAMING DATASET PROCESSING - ALL ROWS FROM ALL FILES")
            print(f"{'='*80}")
        else:
            print(f"\n{'='*80}")
            print(f"📂 STREAMING DATASET PROCESSING - TARGET {self.total_target_rows:,} ROWS")
            print(f"{'='*80}")
        
        total_rows = 0
        first_file = True
        
        # Process files until target rows reached or all files processed
        for i, file_path in enumerate(csv_files, 1):
            if self.total_target_rows is not None and total_rows >= self.total_target_rows:
                break
                
            file_start = time.time()
            file_name = os.path.basename(file_path)
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            if self.total_target_rows is not None:
                remaining_rows = self.total_target_rows - total_rows
                nrows_this_file = min(remaining_rows, self.max_rows_per_file)
            else:
                nrows_this_file = None  # Read all rows
            
            print(f"\n[{i}/{len(csv_files)}] Processing: {file_name} ({file_size_mb:.1f} MB)")
            if nrows_this_file:
                print(f"  - Taking first {nrows_this_file:,} rows")
            else:
                print(f"  - Reading all rows")
            
            # Read specified number of rows from this file
            try:
                chunk = pd.read_csv(file_path, nrows=nrows_this_file, low_memory=False)
            except Exception as e:
                print(f"  ⚠️ Error reading file: {e}")
                continue
            
            if len(chunk) == 0:
                print(f"  ⚠️ Empty file, skipping")
                continue
            
            # Standardize column names
            chunk = NYCTaxiFeatureStandardizer.standardize_dataframe(chunk)
            
            # FIRST file: Extract numerical features
            if first_file:
                self.numerical_features = []
                for col in chunk.columns:
                    if chunk[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                        if col not in ['source_file'] and 'id' not in col.lower():
                            self.numerical_features.append(col)
                
                self.feature_names = self.numerical_features
                first_file = False
                print(f"  Found {len(self.numerical_features)} numerical features")
            
            # Process this chunk
            df_numerical = chunk[self.numerical_features].copy()
            
            # Handle missing values
            for col in self.numerical_features:
                if df_numerical[col].isnull().any():
                    median_val = df_numerical[col].median()
                    df_numerical[col].fillna(median_val, inplace=True)
            
            # Get raw numerical data
            chunk_raw = df_numerical.values.astype(float)
            self.all_data_raw.append(chunk_raw)
            
            rows_in_file = len(chunk)
            total_rows += rows_in_file
            
            file_time = time.time() - file_start
            self.timing_info[file_name] = file_time
            
            print(f"  ✓ Processed {rows_in_file:,} rows in {file_time:.2f}s ({rows_in_file/file_time:.0f} rows/sec)")
            if self.total_target_rows is not None:
                print(f"  Running total: {total_rows:,} / {self.total_target_rows:,}")
            else:
                print(f"  Running total: {total_rows:,}")
            
            gc.collect()
        
        if self.total_target_rows is not None and total_rows < self.total_target_rows:
            print(f"\n⚠️ Warning: Only processed {total_rows:,} rows (target: {self.total_target_rows:,})")
        
        # Combine all raw chunks
        print(f"\n🔗 Combining all raw chunks...")
        if not self.all_data_raw:
            raise ValueError("No data collected from files")
        X_combined = np.vstack(self.all_data_raw)
        
        # Fit scaler on complete dataset
        self.scaler.fit(X_combined)
        X_normalized = self.scaler.transform(X_combined)
        
        total_time = time.time() - start_time
        
        print(f"\n✅ STREAMING COMPLETE")
        print(f"  Total rows: {X_normalized.shape[0]:,}")
        print(f"  Total files: {len(csv_files)}")
        print(f"  Features: {X_normalized.shape[1]}")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  Average speed: {X_normalized.shape[0]/total_time:.0f} rows/sec")
        print(f"{'='*80}\n")
        
        return X_normalized, self.feature_names


class GeminiFeedbackController:
    """Gemini LLM with FEEDBACK LOOP for parameter optimization, using multiple API keys"""

    def __init__(self, api_keys: List[str]):
        self.iteration = 0
        self.history = []
        self.feedback_calls = 0
        self.api_keys = api_keys
        self.current_key_idx = 0
        self.model_name = "gemini-2.0-flash"

        if GEMINI_AVAILABLE and self.api_keys:
            self.clients = []
            for i, key in enumerate(self.api_keys):
                try:
                    client = genai.Client(
                        api_key=key,
                        http_options={"api_version": "v1alpha"},
                    )
                    self.clients.append(client)
                    print(f"✅ Gemini client initialized for key {i + 1}/{len(self.api_keys)}")
                except Exception as e:
                    print(f"⚠️ Failed to initialize client for key {i + 1}: {e}")
                    self.clients.append(None)
            self.current_key_idx = 0
        else:
            self.clients = [None] * len(self.api_keys) if self.api_keys else []
            self.model_name = None
            print("⚠️ Gemini not available or no keys provided, using default parameters")

    def _generate_content(self, prompt: str):
        """Generate content with key rotation on failure"""
        if not GEMINI_AVAILABLE or not self.clients:
            raise Exception("Gemini not available")

        attempts = 0
        start_idx = self.current_key_idx
        while attempts < len(self.clients):
            client = self.clients[self.current_key_idx]
            if client is None:
                self.current_key_idx = (self.current_key_idx + 1) % len(self.clients)
                attempts += 1
                continue

            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                # Rotate to next key for load balancing
                self.current_key_idx = (self.current_key_idx + 1) % len(self.clients)
                return response
            except Exception as e:
                print(f"  ⚠️ Client {self.current_key_idx + 1} failed: {str(e)[:100]}...")
                self.current_key_idx = (self.current_key_idx + 1) % len(self.clients)
                attempts += 1

        # All keys failed
        raise Exception("All Gemini API keys failed. Using default parameters.")

    def get_initial_parameters(self, data_stats: dict) -> dict:
        """Get initial Firefly parameters from Gemini"""

        print(f"\n{'='*80}")
        print(f"🤖 GEMINI LLM - INITIAL PARAMETER OPTIMIZATION")
        print(f"{'='*80}")

        if not GEMINI_AVAILABLE or not self.clients:
            default_params = {"alpha": 0.35, "beta0": 1.2, "gamma": 0.08}
            print(f"  Using default parameters: {default_params}")
            return default_params

        prompt = f"""
You are an expert in optimizing the Firefly Algorithm for clustering tasks.

Dataset Statistics:
- Samples: {data_stats['n_samples']:,}
- Features: {data_stats['n_features']}
- Target Clusters: {data_stats['n_clusters']}
- Sample Size for Firefly: {data_stats['sample_size']:,} ({data_stats['sample_percentage']:.1f}%)

Provide OPTIMAL Firefly Algorithm parameters for this NYC Taxi clustering task.
The Firefly algorithm will run on a SAMPLE of the data, then KMeans will use the found centroids on the FULL dataset.

Return ONLY valid JSON:
{{"alpha": 0.1-0.5, "beta0": 0.8-1.5, "gamma": 0.01-0.2}}
"""

        try:
            print(f"\n  ➤ Querying Gemini for optimal parameters...")
            response = self._generate_content(prompt)

            text = response.text.strip()
            json_start = text.find("{")
            json_end = text.rfind("}") + 1

            if json_start >= 0 and json_end > json_start:
                params = json.loads(text[json_start:json_end])
                self.iteration += 1
                self.history.append({"iteration": self.iteration, "type": "initial", "params": params})

                print(f"\n✅ Gemini suggested parameters:")
                print(f"    α (alpha):  {params['alpha']:.4f}")
                print(f"    β₀ (beta0): {params['beta0']:.4f}")
                print(f"    γ (gamma):  {params['gamma']:.4f}")

                return params
            else:
                raise ValueError("No valid JSON found in Gemini response")

        except Exception as e:
            print(f"\n⚠️ Gemini error: {e}")
            print("  Using default parameters instead.")
            return {"alpha": 0.35, "beta0": 1.2, "gamma": 0.08}
    
    def get_improved_parameters_during_firefly(self, current_params: Dict, 
                                               current_fitness: float, 
                                               previous_fitness: float,
                                               iteration: int) -> Dict:
        """Get improved parameters during Firefly optimization when no improvement"""
        
        if not GEMINI_AVAILABLE or not self.clients:
            return current_params
        
        self.feedback_calls += 1
        
        print(f"\n  🔄 [Iteration {iteration}] No improvement - Requesting new parameters from Gemini...")
        print(f"     Current fitness: {current_fitness:.6f}, Previous: {previous_fitness:.6f}")
        
        prompt = f"""
The Firefly Algorithm is stuck. Suggest NEW parameters to escape local optimum.

Current Parameters:
- α (alpha):  {current_params['alpha']:.4f}
- β₀ (beta0): {current_params['beta0']:.4f}
- γ (gamma):  {current_params['gamma']:.4f}

Performance:
- Current Fitness: {current_fitness:.6f}
- Previous Fitness: {previous_fitness:.6f}
- Iteration: {iteration}
- Stuck: No improvement in last 5 iterations

Suggest DIFFERENT parameters to help algorithm explore better solutions.
Consider:
- Increasing alpha for more randomness
- Adjusting beta0 and gamma for different attraction behavior

Return ONLY valid JSON:
{{"alpha": <0.1-0.5>, "beta0": <0.8-1.5>, "gamma": <0.01-0.2>}}
"""
        
        try:
            response = self._generate_content(prompt)
            
            text = response.text.strip()
            json_start = text.find('{')
            json_end = text.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                new_params = json.loads(text[json_start:json_end])
                
                print(f"  ✅ New parameters received:")
                print(f"     α:  {current_params['alpha']:.4f} → {new_params['alpha']:.4f}")
                print(f"     β₀: {current_params['beta0']:.4f} → {new_params['beta0']:.4f}")
                print(f"     γ:  {current_params['gamma']:.4f} → {new_params['gamma']:.4f}")
                
                self.history.append({
                    'iteration': iteration,
                    'type': 'firefly_feedback',
                    'old_params': current_params,
                    'new_params': new_params,
                    'fitness': current_fitness
                })
                
                return new_params
            else:
                raise ValueError("No valid JSON in response")
                
        except Exception as e:
            print(f"  ⚠️ Gemini feedback error: {e}")
            print(f"  Keeping current parameters")
            return current_params


class StandardKMeans:
    """Standard K-Means with iteration display"""
    
    def __init__(self, n_clusters=6, max_iter=600, min_iter=100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.kmeans = None
        self.labels = None
        self.centers = None
        self.inertia_history = []
        self.time_at_min_iter = None
        self.time_at_max_iter = None
        self.converged_at = None
        
    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit K-Means with iteration tracking"""
        
        print(f"\n{'='*80}")
        print(f"📊 STANDARD K-MEANS CLUSTERING")
        print(f"{'='*80}")
        print(f"\n⚙️  Configuration:")
        print(f"    Clusters: {self.n_clusters}")
        print(f"    Min iterations: {self.min_iter}")
        print(f"    Max iterations: {self.max_iter}")
        
        start_time = time.time()
        
        print(f"\n🔄 Running K-Means iterations...")
        
        best_inertia = float('inf')
        no_improvement = 0
        tolerance = 1e-4
        
        self.kmeans = KMeans(n_clusters=self.n_clusters, init='k-means++', 
                            n_init=1, max_iter=1, random_state=42)
        
        for iteration in range(1, self.max_iter + 1):
            if iteration == 1:
                self.kmeans.fit(X)
            else:
                self.kmeans = KMeans(n_clusters=self.n_clusters, init=self.kmeans.cluster_centers_,
                                    n_init=1, max_iter=1, random_state=42)
                self.kmeans.fit(X)
            
            current_inertia = self.kmeans.inertia_
            self.inertia_history.append(current_inertia)
            
            # Time tracking
            if iteration == self.min_iter:
                self.time_at_min_iter = time.time() - start_time
                print(f"\n    ⏱️  Time at minimum iteration ({self.min_iter}): {self.time_at_min_iter:.2f}s")
            
            # Print every iteration
            improvement = best_inertia - current_inertia
            print(f"    Iteration {iteration:3d}: Inertia = {current_inertia:.2f}, Improvement = {improvement:.2f}")
            
            if iteration >= self.min_iter:
                improvement = best_inertia - current_inertia
                if improvement < tolerance:
                    no_improvement += 1
                    if no_improvement >= 5:
                        self.converged_at = iteration
                        print(f"\n    ✅ Converged at iteration {iteration} (after minimum {self.min_iter})")
                        break
                else:
                    best_inertia = current_inertia
                    no_improvement = 0
            else:
                best_inertia = min(best_inertia, current_inertia)
        else:
            self.converged_at = self.max_iter
            print(f"\n    ✅ Reached maximum iterations ({self.max_iter})")
        
        self.time_at_max_iter = time.time() - start_time
        
        self.labels = self.kmeans.labels_
        self.centers = self.kmeans.cluster_centers_
        
        elapsed_time = time.time() - start_time
        
        print(f"\n✅ K-MEANS COMPLETE")
        print(f"    Final inertia: {self.kmeans.inertia_:.2f}")
        print(f"    Converged at: {self.converged_at} iterations")
        print(f"    Total time: {elapsed_time:.2f}s")
        print(f"{'='*80}\n")
        
        return self.labels, self.centers


class MiniBatchKMeansBaseline:
    """MiniBatch K-Means - Common baseline for large datasets"""
    
    def __init__(self, n_clusters=6, max_iter=600, min_iter=100, batch_size=1024):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.batch_size = batch_size
        self.kmeans = None
        self.labels = None
        self.centers = None
        self.inertia_history = []
        self.time_at_min_iter = None
        self.time_at_max_iter = None
        self.converged_at = None
        
    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit MiniBatch K-Means with iteration tracking"""
        
        print(f"\n{'='*80}")
        print(f"📊 MINIBATCH K-MEANS (BASELINE)")
        print(f"{'='*80}")
        print(f"\n⚙️  Configuration:")
        print(f"    Clusters: {self.n_clusters}")
        print(f"    Min iterations: {self.min_iter}")
        print(f"    Max iterations: {self.max_iter}")
        print(f"    Batch size: {self.batch_size}")
        
        start_time = time.time()
        
        print(f"\n🔄 Running MiniBatch K-Means iterations...")
        
        best_inertia = float('inf')
        no_improvement = 0
        tolerance = 1e-4
        
        self.kmeans = MiniBatchKMeans(n_clusters=self.n_clusters, 
                                      batch_size=self.batch_size,
                                      max_iter=1,
                                      random_state=42,
                                      n_init=1)
        
        for iteration in range(1, self.max_iter + 1):
            if iteration == 1:
                self.kmeans.fit(X)
            else:
                self.kmeans = MiniBatchKMeans(n_clusters=self.n_clusters,
                                            batch_size=self.batch_size,
                                            init=self.kmeans.cluster_centers_,
                                            max_iter=1,
                                            random_state=42,
                                            n_init=1)
                self.kmeans.fit(X)
            
            current_inertia = self.kmeans.inertia_
            self.inertia_history.append(current_inertia)
            
            # Time tracking
            if iteration == self.min_iter:
                self.time_at_min_iter = time.time() - start_time
                print(f"\n    ⏱️  Time at minimum iteration ({self.min_iter}): {self.time_at_min_iter:.2f}s")
            
            # Print every iteration
            improvement = best_inertia - current_inertia
            print(f"    Iteration {iteration:3d}: Inertia = {current_inertia:.2f}, Improvement = {improvement:.2f}")
            
            if iteration >= self.min_iter:
                improvement = best_inertia - current_inertia
                if improvement < tolerance:
                    no_improvement += 1
                    if no_improvement >= 5:
                        self.converged_at = iteration
                        print(f"\n    ✅ Converged at iteration {iteration} (after minimum {self.min_iter})")
                        break
                else:
                    best_inertia = current_inertia
                    no_improvement = 0
            else:
                best_inertia = min(best_inertia, current_inertia)
        else:
            self.converged_at = self.max_iter
            print(f"\n    ✅ Reached maximum iterations ({self.max_iter})")
        
        self.time_at_max_iter = time.time() - start_time
        
        self.labels = self.kmeans.labels_
        self.centers = self.kmeans.cluster_centers_
        
        elapsed_time = time.time() - start_time
        
        print(f"\n✅ MINIBATCH K-MEANS COMPLETE")
        print(f"    Final inertia: {self.kmeans.inertia_:.2f}")
        print(f"    Converged at: {self.converged_at} iterations")
        print(f"    Total time: {elapsed_time:.2f}s")
        print(f"{'='*80}\n")
        
        return self.labels, self.centers


class FireflyOptimizedKMeans:
    """Firefly Algorithm on SAMPLE + K-Means on FULL dataset with Gemini feedback every 5 iterations"""
    
    def __init__(self, n_clusters=6, n_fireflies=30, ff_max_iter=600, ff_min_iter=100,
                 km_max_iter=600, km_min_iter=100,
                 alpha=0.35, beta0=1.2, gamma=0.08, sample_percentage=3.0, 
                 random_seed=42, gemini_controller=None):
        self.n_clusters = n_clusters
        self.n_fireflies = n_fireflies
        self.ff_max_iter = ff_max_iter
        self.ff_min_iter = ff_min_iter
        self.km_max_iter = km_max_iter
        self.km_min_iter = km_min_iter
        self.alpha = alpha
        self.beta0 = beta0
        self.gamma = gamma
        self.sample_percentage = sample_percentage
        self.random_seed = random_seed
        self.gemini_controller = gemini_controller
        
        self.firefly_history = []
        self.kmeans_history = []
        self.optimized_centers = None
        self.labels = None
        self.centers = None
        self.sample_size = 0
        self.X_sample = None
        self.ff_converged_at = None
        self.km_converged_at = None
        self.time_at_ff_min_iter = None
        self.time_at_km_min_iter = None
        self.time_at_ff_max_iter = None
        self.time_at_km_max_iter = None
        
    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit Firefly on SAMPLE + K-Means on FULL dataset"""
        
        print(f"\n{'='*80}")
        print(f"🔥 FIREFLY-OPTIMIZED K-MEANS WITH GEMINI FEEDBACK")
        print(f"{'='*80}")
        
        # STEP 1: Create reproducible sample
        np.random.seed(self.random_seed)
        n_total = X.shape[0]
        
        self.sample_size = max(
            int(n_total * (self.sample_percentage / 100)),
            min(10000, n_total)
        )
        self.sample_size = min(self.sample_size, n_total)
        
        sample_indices = np.random.choice(n_total, self.sample_size, replace=False)
        self.X_sample = X[sample_indices]
        
        actual_percentage = (self.sample_size / n_total) * 100
        
        print(f"\n📊 Sampling Strategy:")
        print(f"    Total dataset: {n_total:,} points")
        print(f"    Sample size: {self.sample_size:,} points ({actual_percentage:.2f}%)")
        
        # STEP 2: Run Firefly optimization on SAMPLE
        print(f"\n⚙️  Firefly Configuration:")
        print(f"    Fireflies: {self.n_fireflies}")
        print(f"    Min iterations: {self.ff_min_iter}")
        print(f"    Max iterations: {self.ff_max_iter}")
        print(f"    Gemini feedback: Every 5 iterations if no improvement")
        print(f"    α (alpha):  {self.alpha:.4f}")
        print(f"    β₀ (beta0): {self.beta0:.4f}")
        print(f"    γ (gamma):  {self.gamma:.4f}")
        
        ff_start = time.time()
        self._firefly_optimize(self.X_sample)
        ff_time = time.time() - ff_start
        
        self.time_at_ff_max_iter = ff_time
        
        print(f"\n✅ FIREFLY OPTIMIZATION COMPLETE")
        print(f"    Best fitness: {max(self.firefly_history):.6f}")
        print(f"    Converged at: {self.ff_converged_at} iterations")
        print(f"    Time: {ff_time:.2f}s")
        if self.gemini_controller:
            print(f"    Gemini feedback calls: {self.gemini_controller.feedback_calls}")
        
        # STEP 3: Run K-Means on FULL dataset
        print(f"\n⚙️  K-Means Configuration (on FULL dataset):")
        print(f"    Dataset: {n_total:,} points")
        print(f"    Min iterations: {self.km_min_iter}")
        print(f"    Max iterations: {self.km_max_iter}")
        
        km_start = time.time()
        self._kmeans_refine(X)
        km_time = time.time() - km_start
        
        total_time = ff_time + km_time
        
        print(f"\n✅ FIREFLY K-MEANS COMPLETE")
        print(f"    Final inertia: {self.kmeans_history[-1]:.2f}")
        print(f"    K-Means converged at: {self.km_converged_at} iterations")
        print(f"    Total time: {total_time:.2f}s")
        print(f"{'='*80}\n")
        
        return self.labels, self.centers
    
    def _firefly_optimize(self, X: np.ndarray):
        """Firefly algorithm with Gemini feedback every 5 iterations if no improvement"""
        
        print(f"\n🔄 Running Firefly optimization...")
        
        n_features = X.shape[1]
        
        # Initialize fireflies
        fireflies = np.zeros((self.n_fireflies, self.n_clusters, n_features))
        for i in range(self.n_fireflies):
            idx = np.random.choice(len(X), self.n_clusters, replace=False)
            fireflies[i] = X[idx]
        
        best_fitness = float('-inf')
        best_centers = None
        no_improvement_count = 0
        previous_best_fitness = float('-inf')
        
        start_time = time.time()
        
        for iteration in range(1, self.ff_max_iter + 1):
            # Calculate fitness for each firefly
            fitness = np.array([self._fitness(f, X) for f in fireflies])
            
            # Track best solution
            max_idx = np.argmax(fitness)
            current_best_fitness = fitness[max_idx]
            
            if current_best_fitness > best_fitness:
                best_fitness = current_best_fitness
                best_centers = fireflies[max_idx].copy()
                no_improvement_count = 0
            else:
                no_improvement_count += 1
            
            self.firefly_history.append(best_fitness)
            
            # Time tracking
            if iteration == self.ff_min_iter:
                self.time_at_ff_min_iter = time.time() - start_time
                print(f"\n    ⏱️  Time at minimum iteration ({self.ff_min_iter}): {self.time_at_ff_min_iter:.2f}s")
            
            # Print every iteration
            print(f"    Iteration {iteration:3d}: Best Fitness = {best_fitness:.6f}")
            
            # GEMINI FEEDBACK: Every 5 iterations if no improvement
            if no_improvement_count >= 5 and self.gemini_controller:
                new_params = self.gemini_controller.get_improved_parameters_during_firefly(
                    current_params={'alpha': self.alpha, 'beta0': self.beta0, 'gamma': self.gamma},
                    current_fitness=best_fitness,
                    previous_fitness=previous_best_fitness,
                    iteration=iteration
                )
                
                # Update parameters
                self.alpha = new_params['alpha']
                self.beta0 = new_params['beta0']
                self.gamma = new_params['gamma']
                
                no_improvement_count = 0
                previous_best_fitness = best_fitness
            
            # Move fireflies toward brighter ones
            for i in range(self.n_fireflies):
                for j in range(self.n_fireflies):
                    if fitness[j] > fitness[i]:
                        r = np.linalg.norm(fireflies[i] - fireflies[j])
                        beta = self.beta0 * np.exp(-self.gamma * r**2)
                        fireflies[i] += beta * (fireflies[j] - fireflies[i]) + \
                                       self.alpha * (np.random.rand(*fireflies[i].shape) - 0.5)
            
            # Early stopping after minimum iterations
            if iteration >= self.ff_min_iter and no_improvement_count >= 10:
                self.ff_converged_at = iteration
                print(f"\n    ✅ Firefly converged at iteration {iteration}")
                break
        else:
            self.ff_converged_at = self.ff_max_iter
        
        self.optimized_centers = best_centers
    
    def _kmeans_refine(self, X: np.ndarray):
        """K-Means refinement on FULL dataset"""
        
        print(f"\n🔄 Running K-Means refinement on FULL dataset...")
        
        best_inertia = float('inf')
        no_improvement = 0
        tolerance = 1e-4
        
        start_time = time.time()
        
        kmeans = KMeans(n_clusters=self.n_clusters, init=self.optimized_centers,
                       n_init=1, max_iter=1, random_state=self.random_seed)
        
        for iteration in range(1, self.km_max_iter + 1):
            if iteration == 1:
                kmeans.fit(X)
            else:
                kmeans = KMeans(n_clusters=self.n_clusters, init=kmeans.cluster_centers_,
                              n_init=1, max_iter=1, random_state=self.random_seed)
                kmeans.fit(X)
            
            current_inertia = kmeans.inertia_
            self.kmeans_history.append(current_inertia)
            
            # Time tracking
            if iteration == self.km_min_iter:
                self.time_at_km_min_iter = time.time() - start_time
                print(f"\n    ⏱️  Time at minimum iteration ({self.km_min_iter}): {self.time_at_km_min_iter:.2f}s")
            
            # Print every iteration
            improvement = best_inertia - current_inertia
            print(f"    Iteration {iteration:3d}: Inertia = {current_inertia:.2f}, Improvement = {improvement:.2f}")
            
            if iteration >= self.km_min_iter:
                improvement = best_inertia - current_inertia
                if improvement < tolerance:
                    no_improvement += 1
                    if no_improvement >= 5:
                        self.km_converged_at = iteration
                        print(f"\n    ✅ K-Means converged at iteration {iteration}")
                        break
                else:
                    best_inertia = current_inertia
                    no_improvement = 0
            else:
                best_inertia = min(best_inertia, current_inertia)
        else:
            self.km_converged_at = self.km_max_iter
        
        self.labels = kmeans.labels_
        self.centers = kmeans.cluster_centers_
    
    def _fitness(self, centers, X):
        """Calculate fitness (inverse WCSS)"""
        distances = np.array([[np.sum((x - c)**2) for c in centers] for x in X])
        labels = np.argmin(distances, axis=1)
        wcss = sum(distances[i, labels[i]] for i in range(len(X)))
        return 1.0 / (1.0 + wcss / len(X))


class ClusteringEvaluator:
    """Comprehensive clustering evaluation"""
    
    @staticmethod
    def evaluate(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Calculate all clustering metrics"""
        
        metrics = {}
        
        if len(np.unique(labels)) > 1:
            metrics['silhouette'] = silhouette_score(X, labels)
        else:
            metrics['silhouette'] = 0.0
        
        metrics['calinski'] = calinski_harabasz_score(X, labels)
        metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
        
        return metrics
    
    @staticmethod
    def display_comparison_3models(std_metrics: Dict, ff_metrics: Dict, baseline_metrics: Dict,
                                   std_time: float, ff_time: float, baseline_time: float):
        """Display detailed comparison for 3 models"""
        
        print(f"\n{'='*100}")
        print(f" CLUSTERING EVALUATION - 3 MODEL COMPARISON")
        print(f"{'='*100}")
        
        print(f"\n{'Metric':<25} {'Standard K-Means':<20} {'Firefly K-Means':<20} {'MiniBatch (Baseline)':<25}")
        print(f"{'-'*100}")
        
        for metric in std_metrics.keys():
            std_val = std_metrics[metric]
            ff_val = ff_metrics[metric]
            baseline_val = baseline_metrics[metric]
            
            print(f"{metric:<25} {std_val:<20.6f} {ff_val:<20.6f} {baseline_val:<25.6f}")
        
        print(f"\n{'Time (seconds)':<25} {std_time:<20.2f} {ff_time:<20.2f} {baseline_time:<25.2f}")
        
        print(f"\n{'='*100}")
        print(f" PERFORMANCE RANKING")
        print(f"{'='*100}")
        
        # Silhouette (higher is better)
        sil_scores = [
            ('Standard K-Means', std_metrics['silhouette']),
            ('Firefly K-Means', ff_metrics['silhouette']),
            ('MiniBatch Baseline', baseline_metrics['silhouette'])
        ]
        sil_scores.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n🏆 Silhouette Score (Higher is Better):")
        for i, (name, score) in enumerate(sil_scores, 1):
            print(f"    {i}. {name:<25} {score:.6f}")
        
        # Calinski-Harabasz (higher is better)
        cal_scores = [
            ('Standard K-Means', std_metrics['calinski']),
            ('Firefly K-Means', ff_metrics['calinski']),
            ('MiniBatch Baseline', baseline_metrics['calinski'])
        ]
        cal_scores.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n🏆 Calinski-Harabasz Score (Higher is Better):")
        for i, (name, score) in enumerate(cal_scores, 1):
            print(f"    {i}. {name:<25} {score:.2f}")
        
        # Davies-Bouldin (lower is better)
        db_scores = [
            ('Standard K-Means', std_metrics['davies_bouldin']),
            ('Firefly K-Means', ff_metrics['davies_bouldin']),
            ('MiniBatch Baseline', baseline_metrics['davies_bouldin'])
        ]
        db_scores.sort(key=lambda x: x[1])
        
        print(f"\n🏆 Davies-Bouldin Score (Lower is Better):")
        for i, (name, score) in enumerate(db_scores, 1):
            print(f"    {i}. {name:<25} {score:.6f}")
        
        # Time efficiency
        time_scores = [
            ('Standard K-Means', std_time),
            ('Firefly K-Means', ff_time),
            ('MiniBatch Baseline', baseline_time)
        ]
        time_scores.sort(key=lambda x: x[1])
        
        print(f"\n⚡ Time Efficiency (Faster is Better):")
        for i, (name, t) in enumerate(time_scores, 1):
            print(f"    {i}. {name:<25} {t:.2f}s")
        
        print(f"\n{'='*100}\n")


class ComprehensiveVisualizer:
    """Create all visualizations for 3 models"""
    
    @staticmethod
    def create_visualizations(X, std_labels, ff_labels, baseline_labels,
                             std_centers, ff_centers, baseline_centers,
                             std_metrics, ff_metrics, baseline_metrics,
                             timing_info,
                             std_history, ff_firefly_history, ff_kmeans_history, baseline_history,
                             sample_info=None, data_dir=None):
        """Create comprehensive visualization dashboard for 3 models"""
        
        print(f"\n{'='*80}")
        print(f"📊 GENERATING VISUALIZATIONS")
        print(f"{'='*80}\n")
        
        print("  Creating static comparison plots...")
        
        fig_static, axes = plt.subplots(3, 3, figsize=(20, 15))
        
        # Row 1: Convergence plots
        axes[0, 0].plot(std_history, 'b-', linewidth=2, label='Standard')
        axes[0, 0].set_title('Standard K-Means Convergence', fontweight='bold')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Inertia')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(ff_kmeans_history, 'r-', linewidth=2, label='Firefly')
        axes[0, 1].set_title('Firefly K-Means Convergence', fontweight='bold')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Inertia')
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[0, 2].plot(baseline_history, 'g-', linewidth=2, label='MiniBatch')
        axes[0, 2].set_title('MiniBatch K-Means Convergence', fontweight='bold')
        axes[0, 2].set_xlabel('Iteration')
        axes[0, 2].set_ylabel('Inertia')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Row 2: Metric comparisons
        metrics_names = list(std_metrics.keys())
        x = np.arange(len(metrics_names))
        width = 0.25
        
        axes[1, 0].bar(x - width, [std_metrics[m] for m in metrics_names], width, label='Standard', color='blue', alpha=0.7)
        axes[1, 0].bar(x, [ff_metrics[m] for m in metrics_names], width, label='Firefly', color='red', alpha=0.7)
        axes[1, 0].bar(x + width, [baseline_metrics[m] for m in metrics_names], width, label='MiniBatch', color='green', alpha=0.7)
        axes[1, 0].set_title('All Metrics Comparison', fontweight='bold')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(metrics_names, rotation=45)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Silhouette comparison
        models = ['Standard', 'Firefly', 'MiniBatch']
        sil_data = [std_metrics['silhouette'], ff_metrics['silhouette'], baseline_metrics['silhouette']]
        colors_sil = ['blue', 'red', 'green']
        axes[1, 1].bar(models, sil_data, color=colors_sil, alpha=0.7)
        axes[1, 1].set_title('Silhouette Score (Higher is Better)', fontweight='bold')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # Time comparison
        times = [
            timing_info['standard_kmeans'],
            timing_info['firefly_kmeans'],
            timing_info['baseline_kmeans']
        ]
        axes[1, 2].barh(models, times, color=colors_sil, alpha=0.7)
        axes[1, 2].set_title('Execution Time (Lower is Better)', fontweight='bold')
        axes[1, 2].set_xlabel('Time (seconds)')
        axes[1, 2].grid(True, alpha=0.3, axis='x')
        
        # Row 3: Additional analysis
        # Firefly fitness
        axes[2, 0].plot(ff_firefly_history, 'orange', linewidth=2)
        title_text = 'Firefly Optimization Fitness'
        if sample_info:
            title_text += f'\nSample: {sample_info["sample_size"]:,} ({sample_info["sample_percentage"]:.2f}%)'
        axes[2, 0].set_title(title_text, fontweight='bold')
        axes[2, 0].set_xlabel('Iteration')
        axes[2, 0].set_ylabel('Fitness')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Performance ranking
        performance_score = []
        for name, metrics_dict in [('Standard', std_metrics), ('Firefly', ff_metrics), ('MiniBatch', baseline_metrics)]:
            score = metrics_dict['silhouette'] + (metrics_dict['calinski'] / 1000) - metrics_dict['davies_bouldin']
            performance_score.append((name, score))
        performance_score.sort(key=lambda x: x[1], reverse=True)
        
        names = [x[0] for x in performance_score]
        scores = [x[1] for x in performance_score]
        axes[2, 1].bar(names, scores, color=['gold', 'silver', 'brown'], alpha=0.7)
        axes[2, 1].set_title('Overall Performance Score', fontweight='bold')
        axes[2, 1].set_ylabel('Composite Score')
        axes[2, 1].grid(True, alpha=0.3, axis='y')
        
        # Winner summary
        axes[2, 2].axis('off')
        summary_text = "🏆 PERFORMANCE SUMMARY 🏆\n\n"
        summary_text += f"Best Silhouette: {names[0]}\n"
        summary_text += f"  Score: {sil_data[models.index(names[0])]:.6f}\n\n"
        summary_text += f"Fastest: {models[times.index(min(times))]}\n"
        summary_text += f"  Time: {min(times):.2f}s\n\n"
        summary_text += f"Overall Winner: {names[0]}\n"
        
        axes[2, 2].text(0.1, 0.5, summary_text, fontsize=14, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        save_path = 'clustering_comparison.png'
        if data_dir:
            save_path = os.path.join(data_dir, save_path)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig_static)
        
        print(f"  ✅ Figure saved to {save_path}\n")


class CompletePipeline:
    """Main pipeline orchestrating the entire analysis with 3 models"""
    
    def __init__(self, n_clusters=6, gemini_keys=None, sample_percentage=3.0, random_seed=42):
        self.n_clusters = n_clusters
        self.gemini_keys = gemini_keys or []
        self.sample_percentage = sample_percentage
        self.random_seed = random_seed
        self.results = {}
        self.timing = {}
        self.data_dir = None
        
    def run(self, data_directory: str):
        """Execute complete pipeline with 3 models"""
        self.data_dir = data_directory
        
        pipeline_start = time.time()
        
        print("\n" + "="*100)
        print(" NYC TAXI CLUSTERING - 3 MODEL COMPARISON WITH GEMINI FEEDBACK")
        print("="*100)
        print(f"  Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Target clusters: {self.n_clusters}")
        print(f"  Sample percentage (Firefly): {self.sample_percentage}%")
        print(f"  Random seed: {self.random_seed}")
        print(f"  Models: Standard K-Means | Firefly K-Means | MiniBatch K-Means (Baseline)")
        print(f"  Gemini keys available: {len(self.gemini_keys)}")
        print("="*100)
        
        # STEP 1: STREAM PROCESS ALL DATA (all rows from all files)
        processor = StreamingDataProcessor(total_target_rows=None)
        X_normalized, feature_names = processor.process_all_files(data_directory)
        self.timing['data_loading'] = sum(processor.timing_info.values())
        
        X_processed = X_normalized
        
        # Calculate sample size for Firefly
        sample_size = max(
            int(X_processed.shape[0] * (self.sample_percentage / 100)),
            min(10000, X_processed.shape[0])
        )
        sample_size = min(sample_size, X_processed.shape[0])
        actual_percentage = (sample_size / X_processed.shape[0]) * 100
        
        # STEP 2: GEMINI SETUP
        gemini_controller = GeminiFeedbackController(self.gemini_keys)
        
        data_stats = {
            'n_samples': X_processed.shape[0],
            'n_features': X_processed.shape[1],
            'n_clusters': self.n_clusters,
            'sample_size': sample_size,
            'sample_percentage': actual_percentage
        }
        
        initial_params = gemini_controller.get_initial_parameters(data_stats)
        
        # STEP 3: MODEL 1 - STANDARD K-MEANS
        print(f"\n{'='*100}")
        print(f" MODEL 1/3: STANDARD K-MEANS")
        print(f"{'='*100}")
        
        std_kmeans = StandardKMeans(n_clusters=self.n_clusters, max_iter=600, min_iter=100)
        std_start = time.time()
        std_labels, std_centers = std_kmeans.fit(X_processed)
        self.timing['standard_kmeans'] = time.time() - std_start
        
        # STEP 4: MODEL 2 - FIREFLY K-MEANS
        print(f"\n{'='*100}")
        print(f" MODEL 2/3: FIREFLY-OPTIMIZED K-MEANS")
        print(f"{'='*100}")
        
        ff_kmeans = FireflyOptimizedKMeans(
            n_clusters=self.n_clusters,
            n_fireflies=30,
            ff_max_iter=600,
            ff_min_iter=100,
            km_max_iter=600,
            km_min_iter=100,
            alpha=initial_params['alpha'],
            beta0=initial_params['beta0'],
            gamma=initial_params['gamma'],
            sample_percentage=self.sample_percentage,
            random_seed=self.random_seed,
            gemini_controller=gemini_controller
        )
        
        ff_start = time.time()
        ff_labels, ff_centers = ff_kmeans.fit(X_processed)
        self.timing['firefly_kmeans'] = time.time() - ff_start
        
        # STEP 5: MODEL 3 - MINIBATCH K-MEANS (BASELINE)
        print(f"\n{'='*100}")
        print(f" MODEL 3/3: MINIBATCH K-MEANS (BASELINE FROM KAGGLE)")
        print(f"{'='*100}")
        
        baseline_kmeans = MiniBatchKMeansBaseline(
            n_clusters=self.n_clusters,
            max_iter=600,
            min_iter=100,
            batch_size=1024
        )
        
        baseline_start = time.time()
        baseline_labels, baseline_centers = baseline_kmeans.fit(X_processed)
        self.timing['baseline_kmeans'] = time.time() - baseline_start
        
        # STEP 6: EVALUATION
        print(f"\n{'='*100}")
        print(f" EVALUATING ALL 3 MODELS")
        print(f"{'='*100}")
        
        evaluator = ClusteringEvaluator()
        std_metrics = evaluator.evaluate(X_processed, std_labels)
        ff_metrics = evaluator.evaluate(X_processed, ff_labels)
        baseline_metrics = evaluator.evaluate(X_processed, baseline_labels)
        
        evaluator.display_comparison_3models(
            std_metrics, ff_metrics, baseline_metrics,
            self.timing['standard_kmeans'],
            self.timing['firefly_kmeans'],
            self.timing['baseline_kmeans']
        )
        
        # STEP 7: VISUALIZATIONS
        timing_info_viz = {
            'files': processor.timing_info,
            'data_loading': self.timing['data_loading'],
            'standard_kmeans': self.timing['standard_kmeans'],
            'firefly_kmeans': self.timing['firefly_kmeans'],
            'baseline_kmeans': self.timing['baseline_kmeans']
        }
        
        sample_info = {
            'sample_size': ff_kmeans.sample_size,
            'sample_percentage': (ff_kmeans.sample_size / X_processed.shape[0]) * 100
        }
        
        ComprehensiveVisualizer.create_visualizations(
            X_processed,
            std_labels, ff_labels, baseline_labels,
            std_centers, ff_centers, baseline_centers,
            std_metrics, ff_metrics, baseline_metrics,
            timing_info_viz,
            std_kmeans.inertia_history,
            ff_kmeans.firefly_history,
            ff_kmeans.kmeans_history,
            baseline_kmeans.inertia_history,
            sample_info=sample_info,
            data_dir=self.data_dir
        )
        
        # STEP 8: FINAL SUMMARY
        total_time = time.time() - pipeline_start
        
        print(f"\n{'='*100}")
        print(f" 🎉 COMPLETE ANALYSIS FINISHED")
        print(f"{'='*100}")
        
        print(f"\n📊 Dataset Statistics:")
        print(f"    Files processed: {len(processor.timing_info)}")
        print(f"    Total rows: {X_processed.shape[0]:,}")
        print(f"    Features: {X_processed.shape[1]}")
        print(f"    Clusters: {self.n_clusters}")
        
        print(f"\n⏱️  Timing Breakdown:")
        print(f"    Data Loading:           {self.timing['data_loading']:>10.2f}s")
        print(f"    Standard K-Means:       {self.timing['standard_kmeans']:>10.2f}s")
        print(f"    Firefly K-Means:        {self.timing['firefly_kmeans']:>10.2f}s")
        print(f"    MiniBatch K-Means:      {self.timing['baseline_kmeans']:>10.2f}s")
        print(f"    {'─'*50}")
        print(f"    Total Time:             {total_time:>10.2f}s ({str(timedelta(seconds=int(total_time)))})")
        
        print(f"\n🏆 Model Performance Summary:")
        
        # Find best model for each metric
        models = ['Standard K-Means', 'Firefly K-Means', 'MiniBatch Baseline']
        
        # Silhouette (higher better)
        sil_scores = [std_metrics['silhouette'], ff_metrics['silhouette'], baseline_metrics['silhouette']]
        best_sil_idx = sil_scores.index(max(sil_scores))
        print(f"    Best Silhouette:        {models[best_sil_idx]:<25} ({sil_scores[best_sil_idx]:.6f})")
        
        # Calinski (higher better)
        cal_scores = [std_metrics['calinski'], ff_metrics['calinski'], baseline_metrics['calinski']]
        best_cal_idx = cal_scores.index(max(cal_scores))
        print(f"    Best Calinski-Harabasz: {models[best_cal_idx]:<25} ({cal_scores[best_cal_idx]:.2f})")
        
        # Davies-Bouldin (lower better)
        db_scores = [std_metrics['davies_bouldin'], ff_metrics['davies_bouldin'], baseline_metrics['davies_bouldin']]
        best_db_idx = db_scores.index(min(db_scores))
        print(f"    Best Davies-Bouldin:    {models[best_db_idx]:<25} ({db_scores[best_db_idx]:.6f})")
        
        # Fastest
        times = [self.timing['standard_kmeans'], self.timing['firefly_kmeans'], self.timing['baseline_kmeans']]
        fastest_idx = times.index(min(times))
        print(f"    Fastest Model:          {models[fastest_idx]:<25} ({times[fastest_idx]:.2f}s)")
        
        print(f"\n🔥 Firefly-Specific Stats:")
        print(f"    Sample size: {sample_info['sample_size']:,} ({sample_info['sample_percentage']:.2f}%)")
        print(f"    Firefly iterations: {ff_kmeans.ff_converged_at}")
        print(f"    K-Means iterations: {ff_kmeans.km_converged_at}")
        print(f"    Gemini feedback calls: {gemini_controller.feedback_calls}")
        
        print(f"\n📈 Iteration Stats:")
        print(f"    Standard K-Means converged at: {std_kmeans.converged_at} iterations")
        print(f"    Firefly (FF phase) converged at: {ff_kmeans.ff_converged_at} iterations")
        print(f"    Firefly (KM phase) converged at: {ff_kmeans.km_converged_at} iterations")
        print(f"    MiniBatch converged at: {baseline_kmeans.converged_at} iterations")
        
        print(f"\nAnalysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*100}\n")
        
        # Store results
        self.results = {
            'std_metrics': std_metrics,
            'ff_metrics': ff_metrics,
            'baseline_metrics': baseline_metrics,
            'std_labels': std_labels,
            'ff_labels': ff_labels,
            'baseline_labels': baseline_labels,
            'std_centers': std_centers,
            'ff_centers': ff_centers,
            'baseline_centers': baseline_centers,
            'feature_names': feature_names,
            'timing': self.timing,
            'total_time': total_time,
            'gemini_history': gemini_controller.history,
            'data_shape': X_processed.shape,
            'sample_info': sample_info,
            'convergence_info': {
                'standard': std_kmeans.converged_at,
                'firefly_ff': ff_kmeans.ff_converged_at,
                'firefly_km': ff_kmeans.km_converged_at,
                'baseline': baseline_kmeans.converged_at
            }
        }
        
        self._save_results()
        return self.results
    
    def _save_results(self):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.data_dir, f'clustering_results_3models_{timestamp}.json')
        
        json_results = {}
        for key, value in self.results.items():
            if isinstance(value, np.ndarray):
                json_results[key] = value.tolist()
            elif isinstance(value, dict):
                json_results[key] = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                                    for k, v in value.items()}
            else:
                json_results[key] = value
        
        with open(filename, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"📁 Results saved to: {filename}")


class Logger(object):
    """Custom logger to write to both console and file"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    """Main execution function"""
    
    # Multiple Gemini API keys
    GEMINI_API_KEYS = [
        "AIzaSyAdVXylrQTDkJjoUzfRVfowAkcwyeA0L6I",
        "AIzaSyBDDGdF7wLWa11LokuYeTwvWQyzp9iEsyw",
        "AIzaSyCF8Gax6UqAKJ0FSG17_7T4NNlwdHKwYdg",
        "AIzaSyDk9jJjUhvyInhkfajKgJiYyplUePp3JKM",
        "AIzaSyAmcbeKs3UrjU4snqtjkWO2NOPFH3bT5Ks"
    ]
    
    # Auto-detect Kaggle environment
    kaggle_path = "/home/user2/.cache/kagglehub/datasets/elemento/nyc-yellow-taxi-trip-data/versions/2"
    if os.path.exists(kaggle_path):
        data_path = kaggle_path
        print("✅ Kaggle environment detected")
        print(f"📂 Data path: {data_path}")
    else:
        # Check if running in background (no tty) - default to current dir if so
        if not sys.stdin.isatty():
            data_path = "."
            print(f"🔄 Running in background: Defaulting to current directory as data path: {data_path}")
        else:
            data_path = input("Enter data directory path: ").strip()
        if not os.path.exists(data_path):
            print(f"❌ Error: Directory not found: {data_path}")
            return None
    
    # Setup logging to file in data directory
    log_file = os.path.join(data_path, 'clustering_output.txt')
    sys.stdout = Logger(log_file)
    
    # Initialize pipeline with all configurations
    pipeline = CompletePipeline(
        n_clusters=6,
        gemini_keys=GEMINI_API_KEYS,
        sample_percentage=1.0,  # 1% sample for Firefly
        random_seed=42
    )
    
    results = pipeline.run(data_path)
    
    # Restore stdout
    sys.stdout.log.close()
    sys.stdout = sys.stdout.terminal
    
    print(f"\n📄 All output logged to: {log_file}")
    
    return results


if __name__ == "__main__":
    results = main()
