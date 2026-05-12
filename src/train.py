import pandas as pd
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Drop CustomerID
df = df.drop("CustomerID", axis=1)

# Features for Clustering
df_cluster = df[
    [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

# Feature Scaling
scaler = StandardScaler()

scaled_data = scaler.fit_transform(df_cluster)

# Train KMeans Model
kmeans = KMeans(
    n_clusters=6,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(scaled_data)

# Silhouette Score
score = silhouette_score(
    scaled_data,
    clusters
)

print(f"Silhouette Score: {score:.4f}")

# Save Model
with open("models/kmeans_model.pkl", "wb") as file:
    pickle.dump(kmeans, file)

# Save Scaler
with open("models/scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print("Model and scaler saved successfully!")