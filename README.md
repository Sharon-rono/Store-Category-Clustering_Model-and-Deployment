# Store-Category-Clustering_Model-and-Deployment
A FastAPI-based machine learning API that uses unsupervised learning (KMeans) to cluster retail stores based on business features and return store category predictions.
### Store Clustering API (Unsupervised Learning)  

This project implements an end-to-end unsupervised machine learning pipeline for clustering retail stores and exposing the model through a REST API built with FastAPI. The goal is to group stores with similar business characteristics and provide a simple interface for assigning new stores to an existing cluster.
### Project Overview  

Retail businesses often need to segment stores based on performance and operational characteristics. In this project, KMeans clustering is used to group stores based on numerical features such as marketing spend, store size, and competitor pricing index.

The trained model is deployed as an API that accepts store attributes and returns:  
  -The cluster ID: A human-readable store category label

#### Features
Unsupervised learning using KMeans clustering  
Feature scaling using a pre-trained scaler  
Model persistence with joblib  
REST API built with FastAPI  
Real-time cluster assignment for new store data  

#### Tech Stack  
* Python  
* NumPy  
* Scikit-learn  
* FastAPI  
* Pydantic  
* Joblib

#### Project Structure
main.py - FastAPI application  
kmeans.joblib - Trained KMeans model  
scaler.joblib - Feature scaler  
features.joblib - Ordered feature names  
labels.joblib - Cluster-to-category mapping  
model_deployment.ipynb - Model training and analysis notebook  
README.md

#### How It Works
* Store features are received through the API  
* Features are ordered using a saved feature list  
* Data is scaled using a pre-trained scaler  
* The KMeans model predicts the cluster  
* The cluster ID is mapped to a business-friendly store category

