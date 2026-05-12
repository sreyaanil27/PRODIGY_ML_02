import streamlit as st
import pandas as pd
import pickle

# Load Model and Scaler
model = pickle.load(open("models/kmeans_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# Page Config
st.set_page_config(
    page_title="Customer Segmentation",
    layout="centered"
)

# Title
st.title("Customer Segmentation")

st.caption("K-Means Clustering Based Customer Segmentation")

st.write(
    """
    Predict customer segments based on age, annual income, and spending behavior.
    """
)

st.divider()

# Input Section
st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=30
    )

    annual_income = st.number_input(
        "Annual Income (k$)",
        min_value=0,
        max_value=200,
        value=50
    )

with col2:

    spending_score = st.number_input(
        "Spending Score (1-100)",
        min_value=1,
        max_value=100,
        value=50
    )

st.divider()

# Prediction
if st.button("Predict Customer Segment"):

    input_data = pd.DataFrame(
        [[
            age,
            annual_income,
            spending_score
        ]],
        columns=[
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    # Scale Input
    scaled_input = scaler.transform(input_data)

    # Predict Cluster
    cluster = model.predict(scaled_input)[0]

    # Cluster Descriptions
    cluster_descriptions = {

        0: {
            "title": "Moderate Spending Customers",
            "description": "Customers in this segment have balanced spending behavior with moderate to high income levels. The age distribution is varied across the cluster."
        },

        1: {
            "title": "Young Balanced Customers",
            "description": "This cluster mainly consists of younger customers with moderate income and average spending patterns."
        },

        2: {
            "title": "High Income Careful Customers",
            "description": "Customers in this segment have high annual income but lower spending behavior, indicating more selective purchasing patterns."
        },

        3: {
            "title": "Premium Customers",
            "description": "These customers have both high income and high spending scores, making them valuable premium shoppers."
        },

        4: {
            "title": "Young High-Spending Customers",
            "description": "This segment contains younger customers with lower to moderate income but very high spending behavior."
        },

        5: {
            "title": "Budget Customers",
            "description": "Customers in this cluster generally show lower spending behavior and lower to moderate income levels."
        }
    }

    st.subheader("Prediction Result")

    st.success(
        cluster_descriptions[cluster]["title"]
    )

    st.write(
        cluster_descriptions[cluster]["description"]
    )

    st.caption(
        "Prediction is based on clustering patterns learned from the dataset."
    )