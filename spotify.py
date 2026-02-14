import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import MinMaxScaler
import plotly.express as px

st.set_page_config(page_title="Spotify Analytics Dashboard", layout="wide")

# -----------------------------
# Generate Synthetic Dataset
# -----------------------------
def generate_dataset(n=1000):
    np.random.seed(42)

    user_names = [f"user_{i}@mail.com" for i in range(1, n+1)]

    data = pd.DataFrame({
        "user_id": range(1, n+1),
        "email": user_names,
        "country": np.random.choice(["India", "USA", "UK", "Canada", "Germany"], n),
        "subscription_type": np.random.choice(["Free", "Premium", "Family", "Student"], n),
        "age": np.random.randint(18, 60, n),
        "total_listening_minutes": np.random.randint(100, 50000, n),
        "songs_played": np.random.randint(50, 5000, n),
        "favorite_genre": np.random.choice(["Pop", "Rock", "Hip-Hop", "Jazz", "Classical", "EDM"], n),
        "skip_rate": np.round(np.random.uniform(0.0, 0.6, n), 2),
        "subscription_date": pd.date_range(start="2020-01-01", periods=n, freq="D")
    })

    return data


# -----------------------------
# Data Cleaning & Processing
# -----------------------------
def clean_transform(df):

    df = df.copy()

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Regex: Extract email username
    df["username"] = df["email"].apply(
        lambda x: re.findall(r"(^[^@]+)", str(x))[0] if "@" in str(x) else "unknown"
    )

    # Convert date
    df["subscription_date"] = pd.to_datetime(df["subscription_date"], errors="coerce")

    # Fill missing numeric values
    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Feature Engi
