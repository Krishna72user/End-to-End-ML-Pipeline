import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from utils import load_yaml



def preprocess():
    configs,params= load_yaml()

    train_dir = os.path.dirname(configs['data']['train_path'])
    test_dir = os.path.dirname(configs['data']['test_path'])
    train_path = configs['data']['train_path']
    test_path = configs['data']['test_path']

    os.makedirs(train_dir,exist_ok=True)
    os.makedirs(test_dir,exist_ok=True)

    # Data injestion
    raw_data = pd.read_csv(configs['data']['raw_path'])

    X = raw_data.drop('Outcome',axis=1)
    y = raw_data['Outcome']

    columns = raw_data.columns

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=params['data_split']['test_size'],random_state=params['data_split']['random_state'])

    # Scaling

    scaler= StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    train_data = pd.DataFrame(np.hstack((X_train_scaled,y_train.values.reshape(y_train.shape[0],1))),
                              columns=columns)
    test_data = pd.DataFrame(np.hstack((X_test_scaled,y_test.values.reshape(y_test.shape[0],1))),columns=columns)

    train_data['Outcome'] = train_data['Outcome'].astype('int16')
    test_data['Outcome'] = test_data['Outcome'].astype('int16')

    train_data.to_csv(train_path,index=False)
    test_data.to_csv(test_path,index=False)
    
if __name__ =='__main__':
    preprocess()