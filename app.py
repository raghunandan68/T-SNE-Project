import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.impute import SimpleImputer

import plotly.express as px

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
RAW_DIR=os.path.join(BASE_DIR,"data","raw")

st.set_page_config(page_title="t-SNE",layout="wide")

st.title("Mall Customer Segmentation Using t-SNE")

st.header("1. Data Loading")

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(RAW_DIR,"Mall_Customers.csv"))

df=load_data()

st.dataframe(df.head(),use_container_width=True)

st.header("2. Preprocessing")

strategy=st.selectbox("Missing Value Strategy",["Mean","Median","Most Frequent","Drop Rows"])

data=df.copy()

if "Gender" in data.columns:
    le=LabelEncoder()
    data["Gender"]=le.fit_transform(data["Gender"])

if strategy=="Drop Rows":
    data=data.dropna()
else:
    fill_map={"Mean":"mean","Median":"median","Most Frequent":"most_frequent"}
    imputer=SimpleImputer(strategy=fill_map[strategy])
    data[data.columns]=imputer.fit_transform(data)

features=["Gender","Age","Annual Income (k$)","Spending Score (1-100)"]

X=data[features]

scaler=StandardScaler()

X_scaled=scaler.fit_transform(X)

st.sidebar.header("Model Settings")

n_clusters=st.sidebar.slider("KMeans Clusters",2,10,5)

perplexity=st.sidebar.slider("Perplexity",5,50,30)

iterations=st.sidebar.slider("t-SNE Iterations",250,1500,1000)

st.header("3. KMeans Clustering")

kmeans=KMeans(n_clusters=n_clusters,random_state=42,n_init=10)

cluster_labels=kmeans.fit_predict(X_scaled)

st.success("KMeans Clustering Completed")


tsne=TSNE(
    n_components=3,
    perplexity=perplexity,
    max_iter=iterations,
    random_state=42
)

X_tsne=tsne.fit_transform(X_scaled)

df_plot=pd.DataFrame(X_tsne,columns=["Dim1","Dim2","Dim3"])

df_plot["Cluster"]=cluster_labels.astype(str)

st.header("4. 3D Cluster Visualization")

fig=px.scatter_3d(
    df_plot,
    x="Dim1",
    y="Dim2",
    z="Dim3",
    color="Cluster",
    opacity=0.7,
    title="Mall Customers t-SNE + KMeans"
)

st.plotly_chart(fig,use_container_width=True)

st.header("5. Cluster Statistics")

cluster_stats=data.copy()

cluster_stats["Cluster"]=cluster_labels

profile=cluster_stats.groupby("Cluster")[features].mean()

st.dataframe(profile,use_container_width=True)

st.header("6. Cluster Distribution")

distribution=cluster_stats["Cluster"].value_counts().reset_index()

distribution.columns=["Cluster","Count"]

st.dataframe(distribution,use_container_width=True)

fig2=px.bar(
    distribution,
    x="Cluster",
    y="Count",
    color="Cluster",
    title="Cluster Distribution"
)

st.plotly_chart(fig2,use_container_width=True)

st.header("7. Cluster Centers")

centers=pd.DataFrame(
    kmeans.cluster_centers_,
    columns=features
)

st.dataframe(centers,use_container_width=True)

st.header("8. Sample Data")

sample_data=cluster_stats.copy()

sample_data["Cluster"]=cluster_labels

st.dataframe(
    sample_data.head(20),
    use_container_width=True
)