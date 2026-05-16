import yaml
import pandas as pd

# Load the configs and params
def load_yaml():
    with open('configs/config.yaml','r') as f:
        configs = yaml.safe_load(f)

    with open('params.yaml','r') as f:
        params = yaml.safe_load(f)
    return configs,params

def load_train_data():
    with open('configs/config.yaml','r') as f:
        configs = yaml.safe_load(f)
    train_data = pd.read_csv(configs['data']['train_path'])
    X = train_data.drop(columns=['Outcome'])
    y = train_data['Outcome']
    return X,y

def load_test_data():
    with open('configs/config.yaml','r') as f:
        configs = yaml.safe_load(f)
    test_data = pd.read_csv(configs['data']['test_path'])
    X = test_data.drop(columns=['Outcome'])
    y = test_data['Outcome']
    return X,y