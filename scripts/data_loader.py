import pandas as pd
import numpy as np
import os, sys

sys.path.append(r'C:\air_quality')

df = pd.read_csv(r'C:\air_quality\Data\Scraped\scraped_data.csv')

from src.data_loader import data_loader

dl = data_loader(df=df)
dl.date_handling().column_drop().dtype_change().data_saving()
