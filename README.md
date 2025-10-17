# Firefly K-Means Clustering for NYC Taxi Data

![NYC Taxi](https://img.shields.io/badge/Topic-NYC%20Taxi-blue?style=flat&logo=python)
![Clustering](https://img.shields.io/badge/Technique-Clustering-green?style=flat&logo=scikit-learn)
![AI Optimized](https://img.shields.io/badge/Optimization-Gemini%20AI-orange?style=flat&logo=google)

A memory-efficient pipeline for clustering NYC yellow taxi trip data using three approaches: **Standard K-Means**, **Firefly Algorithm-optimized K-Means** (with Gemini AI feedback), and **MiniBatch K-Means baseline**. Handles massive datasets by streaming data and sampling for optimization.

---

## Why This Project?

NYC taxi data is vast—millions of trips with coordinates, fares, and more. Traditional clustering often crashes due to high memory usage. This project:

- Processes large datasets efficiently.
- Compares clustering algorithms.
- Uses AI to tune parameters on-the-fly.
- Explores trip patterns like busy zones or fare hotspots.

---

## Key Features

- **Streaming Data Loader**: Reads CSV files in chunks, standardizes columns, handles missing values. No full memory load required.
- **Three Clustering Models**:
  - **Standard K-Means**: Classic iteration-tracked convergence.
  - **Firefly K-Means**: Optimizes centroids on a small sample, then refines on full data. Gemini AI adjusts parameters if stuck.
  - **MiniBatch K-Means**: Fast baseline for large datasets.
- **Gemini AI Integration**: Rotates API keys for robust parameter optimization. Feedback loop every 5 stalled iterations.
- **Evaluation & Visualization**: Silhouette, Calinski-Harabasz, Davies-Bouldin scores. Plots convergence and comparisons.
- **Memory Optimization**: Garbage collection, sampling, incremental processing. Perfect for low-RAM environments like Kaggle.
- **Logging & Saving**: Console logs, JSON results, PNG plots.

---

## Quick Setup

1. **Clone the repository and navigate into it:**
git clone https://github.com/RohitShidling/FireFly_K-Mean.git
cd FireFly_K-Mean

markdown
Copy code

2. **Install dependencies (Python 3.8+):**
pip install numpy pandas scikit-learn matplotlib seaborn google-generativeai umap-learn

yaml
Copy code
> For Gemini AI: Add your API keys in `main()`.

3. **Get NYC Taxi Data:**
- Kaggle: [NYC Yellow Taxi Trip Records](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data)
- Or point to your local CSV directory (e.g., `2016/` with monthly files).

---

## Usage

Run the full pipeline:
python main.py

markdown
Copy code

- Auto-detects Kaggle path or prompts for directory.
- Outputs:
  - Console logs
  - `clustering_output.txt`
  - `clustering_results_*.json`
  - `clustering_comparison.png`

Customize parameters like `n_clusters=6` or `sample_percentage=1.0` in `CompletePipeline`.

**Example output snippet:**
🏆 Silhouette Score: Firefly K-Means (0.452123)
Best Davies-Bouldin: Firefly K-Means (0.789456)
Total Time: 2m 15s

yaml
Copy code

---

## Code Structure

- **NYCTaxiFeatureStandardizer**: Column renaming & normalization.
- **StreamingDataProcessor**: Efficient chunk-by-chunk data processing.
- **GeminiFeedbackController**: AI parameter tuning.
- **StandardKMeans / MiniBatchKMeansBaseline / FireflyOptimizedKMeans**: Clustering models.
- **ClusteringEvaluator**: Metrics calculation.
- **ComprehensiveVisualizer**: Plotting convergence, metrics, and comparisons.
- **CompletePipeline**: Orchestrates the entire workflow.
- **main()**: Entry point with logging.

---

## Sample Results

| Model              | Silhouette | Calinski | Davies-Bouldin | Time (s) |
|--------------------|------------|----------|----------------|----------|
| Standard K-Means   | 0.423      | 1250     | 0.912          | 45.2     |
| Firefly K-Means    | 0.451      | 1321     | 0.784          | 128.6    |
| MiniBatch K-Means  | 0.398      | 1189     | 0.956          | 28.4     |

**Insights:**

- Firefly often tops silhouette (+5–10%) due to global search.
- MiniBatch is fastest (~30s), Firefly ~2min, Standard ~1min.
- Clusters reveal Manhattan hotspots, airport runs, and popular fare zones.

---
