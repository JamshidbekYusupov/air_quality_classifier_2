import pandas as pd
import numpy as np 
import os, sys

sys.path.append(r'C:\air_quality')

url = r'C:\air_quality\Data\Raw_data\raw_data.csv'
df = pd.read_csv(url)

target = 'Category'
from src.engineering import engineering

data_engineering = engineering(df=df, target=target)

data_engineering.feature_adding()
data_engineering.feature_selction()
data_engineering.skewness_handling()
data_engineering.oversampling()
data_engineering.data_saving()