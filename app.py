import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import plotly.express as px

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
RAW_DIR=os.path.join(BASE_DIR,"data","raw")

st.set_page_config(page_title="t-SNE + KMeans",layout="wide")
st.title("t-SNE + KMeans Clustering")

st.header("1. Data Loading")

@st.cache_data
def load_data(): return pd.read_csv(os.path.join(RAW_DIR,"mnist_train.csv"))

df=load_data()

st.dataframe(df.head(),use_container_width=True)

label_col="label"
X=df.drop(columns=[label_col])
y=df[label_col]

st.header("2. Preprocessing")

strategy=st.selectbox("Missing Value Strategy",["Mean","Median","Most Frequent","Drop Rows"])

if strategy=="Drop Rows":
    X=X.dropna()
else:
    fill_map={"Mean":"mean","Median":"median","Most Frequent":"most_frequent"}
    imputer=SimpleImputer(strategy=fill_map[strategy])
    X[X.columns]=imputer.fit_transform(X)

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)


n_clusters=st.sidebar.slider("KMeans Clusters",2,15,10)
perplexity=st.sidebar.slider("Perplexity",5,50,30)
iterations=st.sidebar.slider("t-SNE Iterations",250,1500,1000)
sample_size=st.sidebar.slider("Sample Size",500,5000,2000)

X_sample=X_scaled[:sample_size]
y_sample=y[:sample_size]

st.header("3. KMeans Clustering")

kmeans=KMeans(n_clusters=n_clusters,random_state=42,n_init=10)

cluster_labels=kmeans.fit_predict(X_sample)

st.success("KMeans Clustering Done")

tsne=TSNE(
    n_components=3,
    perplexity=perplexity,
    max_iter=iterations,
    random_state=42
)

X_tsne=tsne.fit_transform(X_sample)

df_plot=pd.DataFrame(X_tsne,columns=["Dim1","Dim2","Dim3"])
df_plot["KMeans_Cluster"]=cluster_labels.astype(str)
df_plot["True_Label"]=y_sample.values.astype(str)

st.header("4. 3D Visualization (t-SNE + Clusters)")

fig=px.scatter_3d(
    df_plot,
    x="Dim1",
    y="Dim2",
    z="Dim3",
    color="KMeans_Cluster",
    symbol="True_Label",
    opacity=0.7,
    title="t-SNE 3D + KMeans Clusters"
)

st.plotly_chart(fig,use_container_width=True)

st.header("5. Cluster Statistics")

st.dataframe(df_plot.groupby("KMeans_Cluster").size().reset_index(name="Count"))

st.header("6. Sample Data")

st.dataframe(df_plot.head(20),use_container_width=True)