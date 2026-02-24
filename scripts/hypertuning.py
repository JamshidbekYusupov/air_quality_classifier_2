import pandas as pd
import numpy as np 
import os, sys
from sklearn.ensemble import RandomForestClassifier 
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
sys.path.append(r'C:\air_quality')

from src.hyper_param import base_pipeline

data_path = r'C:\air_quality\Data\Engineered_Data\engineered.csv'
df = pd.read_csv(data_path)

target = 'Category'

models = {
    "Random_Forest": RandomForestClassifier(random_state=42), 
    "Decision_Tree": DecisionTreeClassifier(random_state=42),
    "OvO": LogisticRegressionCV(max_iter=1000, random_state=42), 
    "OvR": LogisticRegressionCV(max_iter=1000, random_state=42) 
}

for name, model in models.items(): 

    if name == "OvO":
        model = OneVsOneClassifier(model)
    if name =="OvR":
        model = OneVsRestClassifier(model)
    
    basic_pipe = base_pipeline(df=df, model=model, model_name=name,
                                target=target)
    
    basic_pipe.feature_preparation()
    basic_pipe.fit()
    basic_pipe.model_saving()
    basic_pipe.predicting()
    basic_pipe.evaluvating()
    basic_pipe.metrics_saving()