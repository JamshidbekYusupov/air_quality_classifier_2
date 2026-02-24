import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from collections import Counter

log_path = r'C:\air_quality\Logging\engineering.log'

logging.basicConfig(
    filename= log_path,
    filemode='a',
    level=logging.INFO,
    format = '%(asctime)s-%(levelname)s-%(message)s'
)


class engineering:

    def __init__(self, df:pd.DataFrame, target:str ):
        self.df = df
        self.target = target
        self.X = df.drop(target, axis=1)
        self.y = df[target]
    
    def feature_adding(self):
        ## Feature adding
        try:
            self.df['Season'] = self.df['Month'].map({ 12: 'Winter', 1: 'Winter', 2: 'Winter',
                                                      3: 'Spring', 4: 'Spring', 5: 'Spring', 
                                                      6: 'Summer', 7: 'Summer', 8: 'Summer',
                                                      9: 'Fall',   10: 'Fall',  11: 'Fall'})

            # Feature Interraction
            self.df['Month_x_Sites'] = self.df['Month'] * self.df['Number of Sites Reporting']
            self.df['AQI_x_Sites']   = self.df['AQI'] * self.df['Number of Sites Reporting']

            logging.info('Feature adding is done')
        except Exception as e:
            logging.error('Error while adding features')
            raise
    def feature_selction(self):
        try:

            # self.X = self.df.drop(self.target, axis=1)
            # y = self.df[self.target]

            x_encoder = LabelEncoder()

            cat_cols = self.X.select_dtypes(exclude=[np.number]).columns.to_list()

            for col in cat_cols:
                self.X[col] = x_encoder.fit_transform(self.X[col])

            y_encoder = LabelEncoder()

            self.y = y_encoder.fit_transform(self.y)

            rf = RandomForestClassifier()

            rf = rf.fit(self.X, self.y)

            feature_importance = rf.feature_importances_
            feature_importance = pd.Series(feature_importance, index=self.X.columns).sort_values(ascending=False)

            important_features = feature_importance[feature_importance > 0.003276].index.to_list()

            self.X = self.df[important_features]

            self.df = self.df[important_features]

            logging.info(f"Feature selection is done. Selected features are: {important_features}")
            
            return self
        except Exception as e: 
            logging.error(f'Error while feature selection processe. Error: {e}')
            raise
    
    def skewness_handling(self):

        try:
            # self.X = self.df.drop(columns=self.target)
            # y = self.df[self.target]
            num_cols = self.X.select_dtypes(include=[np.number]).columns.to_list()

            skewness = self.X[num_cols].skew()

            skewed_features = skewness[abs(skewness) > 0.60].index.to_list()

            for col in skewed_features:
                if (self.X[col] >= 0).all():
                   self.X[col] = np.log1p(self.X[col])

                   

            self.df = pd.concat([self.X, pd.Series(self.y, name=self.target, index=self.X.index)], axis= 1)
            logging.info(f'Skewnes is handled successfully. Skewed Features: {skewed_features}')

            return self
        except Exception as e:
            logging.error(f'Error while handling skewness. Error: {e}')

    def oversampling(self):
        try:

            le = LabelEncoder()

            cat_cols = self.X.select_dtypes(exclude=[np.number]).columns.to_list()

            for col in cat_cols:
                self.X[col]  = le.fit_transform(self.X[col])

            smote = SMOTE(random_state=42, k_neighbors=1)
            self.X, self.y = smote.fit_resample(self.X, self.y)

            logging.info(f'Over sampling with SMOTE is done. Categories: {Counter(self.y)}')
            return self
        except Exception as e:
            logging.error(f'Error while Over Sampling. Error: {e}')
            raise
    
    def data_saving(self):

        try: 
            self.df = pd.concat([self.X, pd.Series(self.y, name=self.target, index=self.X.index)], axis= 1)

            out_dir = r'C:\air_quality\Data\Engineered_Data'
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, 'engineered.csv')
            self.df.to_csv(out_path, index = False)
            logging.info(f'Engineered data is saved at {out_path}')
            return self
        except Exception as e:
            logging.error(f'Error while saving data : {e}')
            raise





