from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

scaler = joblib.load('scaler.joblib')
model = joblib.load('kmeans.joblib')
feature_names = joblib.load('features.joblib')
labels = joblib.load('labels.joblib')

app = FastAPI(title='Store clustering API')

class StoreFeatures(BaseModel):
    Marketing_Spend: float
    Store_Size: float
    Competitor_Price_Index: float

@app.get('/')
def root():
    return{'message':'store clustering is up'}

@app.post('/cluster')
def assign_cluster(data: StoreFeatures):
   x = np.array([[getattr(data,f) for f in feature_names]])
   x_scaled = scaler.transform(x)
   cluster_id = int(model.predict(x_scaled)[0])
   store_category = labels.get(cluster_id, 'unknown')
   return{
       'cluster_id':cluster_id,
       'store_category':store_category
   }