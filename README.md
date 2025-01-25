# Customer Segmentation Analysis Project

## Problem Statement
Modern businesses struggle with:
- Understanding diverse customer bases
- Delivering personalized marketing
- Optimizing customer engagement
- Inefficient resource allocation
- Poor customer retention rates

This project implements machine learning-based customer segmentation to address these challenges by identifying distinct customer groups based on behavior patterns.

## Project Architecture

```
customer-segmentation/
├── data/                      # Data storage
│   └── customer_data.csv      # Generated customer data
├── src/                       # Source code
│   ├── data_generator.py      # Creates synthetic data
│   ├── preprocessing.py       # Data cleaning & feature engineering
│   ├── clustering.py          # Implements clustering algorithms
│   └── visualization.py       # Creates interactive visualizations
├── notebooks/                 # Jupyter notebooks
│   └── analysis.ipynb        # Exploratory analysis
├── requirements.txt          # Dependencies
└── README.md                # Documentation
```

## Core Logic & Implementation Details

### 1. Data Generation (`data_generator.py`)
- **Purpose**: Creates realistic customer behavior data
- **Features Generated**:
  - Age (18-90 years)
  - Income ($20k-$150k)
  - Spending Score (0-100)
  - Purchase Frequency (1-100 purchases/year)
  - Last Purchase Date
- **Implementation Logic**:
  ```python
  # Uses normal distributions for realistic data
  age = np.random.normal(45, 15, num_records)
  income = np.random.normal(60000, 20000, num_records)
  ```
- **Why**: Synthetic data allows testing segmentation strategies without privacy concerns

### 2. Data Preprocessing (`preprocessing.py`)
- **Purpose**: Prepares raw data for clustering
- **Key Steps**:
  1. Feature Engineering:
     ```python
     # Convert dates to recency
     df['recency'] = pd.to_datetime('now') - pd.to_datetime(df['last_purchase'])
     ```
  2. Feature Selection:
     - Recency (days since last purchase)
     - Purchase Frequency
     - Spending Score
  3. Data Scaling:
     ```python
     scaler = StandardScaler()
     X_scaled = scaler.fit_transform(X)
     ```
- **Why**: Normalized features ensure equal weight in clustering

### 3. Clustering Implementation (`clustering.py`)
- **Purpose**: Segments customers into distinct groups
- **Algorithms Used**:
  1. K-means Clustering:
     ```python
     # Find optimal number of clusters
     silhouette_scores = []
     for k in range(2, max_k + 1):
         kmeans = KMeans(n_clusters=k)
         score = silhouette_score(X, labels)
     ```
  2. Hierarchical Clustering (validation)
- **Key Components**:
  - Optimal cluster selection using Silhouette Score
  - Cluster analysis and profiling
  - Model comparison and validation
- **Why**: K-means offers efficient, interpretable customer segments

### 4. Visualization (`visualization.py`)
- **Purpose**: Creates interactive insights
- **Visualization Types**:
  1. 3D Scatter Plots:
     ```python
     fig = px.scatter_3d(df, 
                         x='recency',
                         y='frequency',
                         z='monetary',
                         color='cluster')
     ```
  2. Radar Charts for Cluster Profiles
  3. Silhouette Score Analysis
- **Why**: Visual insights aid in understanding segment characteristics

## Mathematical Foundation

### 1. K-means Clustering
- **Algorithm**: Minimizes within-cluster variance
- **Objective Function**:
  ```
  argmin Σ Σ ||x_i - μ_k||²
  ```
  where:
  - x_i: customer data point
  - μ_k: cluster centroid
  - k: number of clusters

### 2. Feature Scaling
- **StandardScaler**:
  ```
  z = (x - μ) / σ
  ```
  where:
  - x: original value
  - μ: mean
  - σ: standard deviation

### 3. Silhouette Score
- **Formula**:
  ```
  s = (b - a) / max(a, b)
  ```
  where:
  - a: intra-cluster distance
  - b: nearest-cluster distance

## Results & Business Impact

### 1. Customer Segments Identified
- High-Value Loyalists
- Price-Sensitive Buyers
- Occasional Shoppers
- At-Risk Customers

### 2. Business Applications
- **Targeted Marketing**:
  - Personalized promotions
  - Custom communication strategies
- **Resource Optimization**:
  - Focused customer retention
  - Efficient campaign spending
- **Customer Experience**:
  - Tailored product recommendations
  - Personalized service levels

## Running the Project

1. **Setup Environment**:
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Generate Data**:
```bash
python src/data_generator.py
```

3. **Run Analysis**:
```bash
python src/clustering.py
python src/visualization.py
```

## Future Enhancements

1. **Technical Improvements**:
- Real-time clustering
- Advanced feature engineering
- Model deployment pipeline

2. **Business Features**:
- Product affinity analysis
- Churn prediction integration
- Customer lifetime value prediction

## Dependencies
- Python 3.8+
- pandas
- numpy
- scikit-learn
- plotly

## License
MIT License