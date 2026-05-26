import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Title and description
st.set_page_config(page_title="Iris Flower Classifier")
st.title("🌸 Iris Flower Species Predictor")
st.markdown("Adjust the sliders to see which iris species the model predicts!")

# Load data and train model (runs once)
@st.cache_data
def load_and_train():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    X = df
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)
    return model, iris.feature_names, iris.target_names

model, feature_names, target_names = load_and_train()

# Create sliders for user input
st.subheader("Enter flower measurements:")

sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.0, 0.1)
sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 1.5, 0.1)
petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 0.2, 0.1)

# Make prediction
input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
prediction = model.predict(input_data)[0]
species = target_names[prediction]

# Show result
st.subheader("Prediction:")
st.success(f"**{species}**")

# Show measurements for debugging
with st.expander("Show raw input"):
    st.write(f"Features: {input_data[0]}")