import pandas as pd 
import numpy as np 
import logging 
import os 
import joblib
from sklearn.compose import ColumnTransformer 
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer 
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
import pandas as pd
import numpy as np 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


log_path = r'C:\air_quality\Logging\hyper_log.log'

logging.basicConfig(
    filename=log_path, 
    filemode='a', 
    level = logging.INFO, 
    format = '%(asctime)s-%(levelname)s-%(message)s'
)

logging.info('Hyperparameter tuning process has started')

class base_pipeline(BaseEstimator):

    def __init__(self, df: pd.DataFrame, model, model_name, target:str):
        self.df = df.copy()
        self.model_algorithm = model
        self.target = target
        self.model_name = model_name
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.preprocessor = None
        self.metrics = {}
        self.y_pred = None
        self.model = None

    try:

        def feature_preparation(self): 

            self.df = self.df.dropna(subset=self.target)
            X = self.df.drop(columns = self.target)
            y = self.df[self.target]

            num_cols = X.select_dtypes(include = [np.number]).columns.to_list()
            cat_cols = X.select_dtypes(exclude = [np.number]).columns.to_list()

            num_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('scalar', MinMaxScaler())
            ])

            cat_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encode', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
            ])

            self.preprocessor = ColumnTransformer([
            ('num', num_pipe, num_cols),
            ('cat', cat_pipe, cat_cols)
            ])
            logging.info('Numeric and Categorical Pipelines are done for hyperparameter tuning')
            return X, y
    except Exception as e:
        logging.error('Error while creating Column transforming for hyperparameter tuning')
    
    try:

        def fit(self):

            X, y = self.feature_preparation()

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            if self.model_algorithm is None: 
                raise ValueError('Model algorithm is not provided, please provide it first')
            
            self.model = Pipeline([
                ('preprocessor', self.preprocessor),
                ('model', self.model_algorithm)
            ])

            # param_dist = {
            #     'n_estimators': [50, 100, 150],
            #     'max_depth': [None, 10, 20, 30],
            #     'min_samples_split': [2, 4, 6],
            #     'min_samples_leaf': [1, 2, 4],
            #     'max_features': ['sqrt', 'log2']
            # }

            # self.model  = GridSearchCV(self.model_algorithm, param_grid=param_dist, cv=3)

            # self.model.fit(self.X_train, self.y_train)

            # rf_gird = RandomForestClassifier(**self.model.best_params_)

            # rf_gird.fit(self.X_train, self.y_train)

            self.model.fit(self.X_train, self.y_train)

            logging.info(f'{self.model_name} is trained successfully')
    except Exception as e:
        logging.error(f'Error while training the model for hyperparameter tuning: {e}')
        raise

    def model_saving(self): 
        try:
            out_dir  = r'C:\air_quality\Models\hyper_models'
            os.makedirs(out_dir, exist_ok= True)
            out_path = os.path.join(out_dir, f'{self.model_name}.joblib')
            joblib.dump(self.model, out_path)
            logging.info(f'{self.model_name} was saved at {out_path}')
            return self
        except Exception as e:
            logging.error(f'Error while saving {self.model_name}: Error: {e}')
            raise
    def predicting(self):
            try:
                self.y_pred = self.model.predict(self.X_test)
                logging.info(f'Prediction is done for {self.model_name}')
                return self
            except Exception as e:
                logging.error(f'Error while predicting X_test for{self.model_name}')
                raise
    def evaluvating(self):
        try:
            self.metrics[f'{self.model_name}_accuracy'] = accuracy_score(self.y_test, self.y_pred)
            self.metrics[f'{self.model_name}_precision'] = precision_score(self.y_test, self.y_pred, average='weighted', zero_division=True)
            self.metrics[f'{self.model_name}_recall'] =recall_score(self.y_test, self.y_pred, average='weighted', zero_division=True)
            self.metrics[f'{self.model_name}_f1'] = f1_score(self.y_test, self.y_pred, average='weighted', zero_division=True)
            return self
        
        except Exception as e: 
            logging.error(f'Error while calculating metrics for {self.model_name}')
            raise
    def metrics_saving(self):

        
        try: 
            out_dir = r'C:\air_quality\Metrics\Hyper_metrics'

            df = pd.DataFrame([self.metrics])

            os.makedirs(out_dir, exist_ok= True)
            out_path = os.path.join(out_dir, f'{self.model_name}_metrics.csv')

            df.to_csv(out_path, index=False)

            logging.info(f'Metrics for {self.model_name} is saved at {out_dir}')

            return self
        except Exception as e: 
            logging.error(f'Error while saving metrics for {self.model_name}. Error: {e}')
            raise
