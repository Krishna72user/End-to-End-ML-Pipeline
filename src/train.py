from sklearn.ensemble import RandomForestClassifier
from utils import load_yaml,load_train_data
import pickle
import os
from sklearn.model_selection import train_test_split,GridSearchCV
import mlflow
from sklearn.metrics import accuracy_score,precision_score,recall_score
from mlflow.models import infer_signature
from urllib.parse import urlparse
from dotenv import load_dotenv

def train():
    _,params = load_yaml()

    X,y = load_train_data()

    with mlflow.start_run(run_name='Training Run'):

        # Train and validation split 
        X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=params['data_split']['val_size'],random_state=params['data_split']['random_state'])

        n_estimators= params['train']['n_estimators']
        model_path = params['train']['model']
        model_dir = os.path.dirname(params['train']['model'])

        max_depth = params['train']['max_depth']
        max_features = params['train']['max_features']

        mlflow.log_param('max_depth',max_depth)
        mlflow.log_param('n_estimators',n_estimators)
        mlflow.log_param('max_features',max_features)

        model = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,max_features=max_features,n_jobs=-1)

        model.fit(X_train,y_train)

        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val,y_pred)
        precision = precision_score(y_val,y_pred)
        recall = recall_score(y_val,y_pred)

        signature= infer_signature(
            X_val,model.predict(X_val)
        )

        mlflow.log_metric('Accuracy',acc)
        mlflow.log_metric('Precision',precision)
        mlflow.log_metric('Recall',recall)

        parsed = urlparse(mlflow.get_tracking_uri())
        if parsed.scheme !='file':
            mlflow.sklearn.log_model(
                sk_model=model,
                name='random_forest',
                signature=signature,
                input_example=X_val,
                registered_model_name='RandomForest'
            )
        else:
            mlflow.sklearn.log_model(
                sk_model=model,
                name='random_forest',
                signature=signature,
                input_example=X_val,
            )
        os.makedirs(model_dir,exist_ok=True)

        with open(model_path,'wb') as f:
            pickle.dump(model,f)
            

if __name__ == '__main__':
    load_dotenv()
    mlflow.set_tracking_uri('https://dagshub.com/Krishna72user/ML-Pipeline.mlflow')
    mlflow.set_experiment("ML-Pipeline")
    train()
