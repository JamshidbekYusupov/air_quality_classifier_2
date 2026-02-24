import pandas as pd
import numpy as np
import os
import logging 

log_path = r'C:\air_quality\Logging\data_loadr.log'
logging.basicConfig(
    filename=log_path,
    filemode='a',
    level=logging.INFO, 
    format = '%(asctime)s-%(levelname)s-%(message)s'
)

logging.info('Data Loading has started')

class data_loader:
    def __init__(self, df):
        self.df = df
    
    try:
        def date_handling(self):

            self.df['Date'] = pd.to_datetime(self.df['Date'])
            self.df['Month'] = self.df['Date'].dt.month
            self.df['Year'] = self.df['Date'].dt.year 
            self.df['Day'] = self.df['Date'].dt.day
            logging.info('Date handling is done')
            return self
    except Exception as e: 
        logging.error("Error while date handling")
        raise
    
    try:

        def column_drop(self):
            self.df = self.df.drop(columns=['State Name', 'county Name', 
                                            'State Code', 'County Code',
                                            'Year'])
            self.df.drop('Date', axis = 1, inplace= True)
            self.df = self.df[self.df['Category'] != 'Hazardous']
            logging.info('Unnecesary columns are dropped')
            return self
    except Exception as e:
        logging.error('Error while droping columns')
        raise
    
    try: 

        def dtype_change(self):
            self.df['Defining Site'] = self.df['Defining Site'].replace("-", "", 
                                                                    regex=True)
            self.df['Defining Site'] = self.df['Defining Site'].astype(int)

            logging.info('Data Type has done')
            return self
    except Exception as e: 
        logging.error('Error while type chaning')
        raise
    

    try: 
        def data_saving(self):
            out_dir = r'C:\air_quality\Data\Raw_data'
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "raw_data.csv")
            self.df.to_csv(out_path, index=False)
            logging.info(f'Data is saved at {out_dir}')
            return self
    except Exception as e:
        logging.error(f'Erro while data saving {e}')