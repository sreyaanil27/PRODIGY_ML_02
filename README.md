# Customer Segmentation using K-Means Clustering

This project applies K-Means Clustering to segment retail store customers based on their purchasing behavior and demographic information.

The model groups customers using:
- Age
- Annual Income
- Spending Score

## Project Workflow

### 1. Exploratory Data Analysis
Performed detailed EDA to understand:
- Customer age distribution
- Income distribution
- Spending behavior
- Relationships between features
- Outlier detection

### 2. Data Preprocessing
- Removed unnecessary columns
- Selected relevant clustering features
- Applied feature scaling using StandardScaler

### 3. K-Means Clustering
Implemented K-Means clustering to group customers into meaningful segments.

### 4. Cluster Validation
Used:
- Elbow Method
- Silhouette Score

Final Silhouette Score:
```python
0.4284
```

### 5. Cluster Visualization
Created a 3D visualization using:
- Age
- Annual Income
- Spending Score

to better understand cluster separation.

### 6. Customer Segment Interpretation

#### Cluster 0 – Moderate Spending Customers
Customers in this segment have balanced spending behavior with moderate to high income levels. The age distribution is varied across the cluster.

#### Cluster 1 – Young Balanced Customers
This cluster mainly consists of younger customers with moderate income and average spending patterns.

#### Cluster 2 – High Income Careful Customers
Customers in this segment have high annual income but lower spending behavior, indicating more selective purchasing patterns.

#### Cluster 3 – Premium Customers
These customers have both high income and high spending scores, making them valuable premium shoppers.

#### Cluster 4 – Young High-Spending Customers
This segment contains younger customers with lower to moderate income but very high spending behavior.

#### Cluster 5 – Budget Customers
Customers in this cluster generally show lower spending behavior and lower to moderate income levels.

## Streamlit Application

A Streamlit web application was developed to:
- Input customer details
- Predict customer segment
- Display cluster interpretation

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Run Locally

### Train Model

```bash
python src/train.py
```

### Run Streamlit App

```bash
python -m streamlit run app.py
```

## Dataset

Mall Customer Segmentation Dataset:
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python