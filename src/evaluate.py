import mlflow
from utils import load_test_data,load_yaml
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
import pickle
import json
import os
from mlflow.models import infer_signature
from dotenv import load_dotenv

def evaluate():
    configs,_ = load_yaml()

    X_test,y_test = load_test_data()
    with mlflow.start_run(run_name='Evaluation Run'):
        model_path = configs['model']['model_path']
        with open(model_path,'rb') as f:
            model = pickle.load(f)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test,y_pred)
        precision = precision_score(y_test,y_pred)
        recall = recall_score(y_test,y_pred)
        f1 = f1_score(y_test,y_pred)

        signature = infer_signature(X_test,model.predict(X_test))

        model_info =mlflow.sklearn.log_model(
            sk_model=model,
            name='random_forest',
            signature=signature,
            input_example=X_test[:5]
        )

        metrics = {
            'accuracy':accuracy,
            'precision':precision,
            'recall':recall,
            'f1_score':f1
        }
        mlflow.log_metrics(metrics=metrics)
        
        report_path = configs['evaluation']['report_path']
        report_dir = os.path.dirname(report_path)
        
        os.makedirs(report_dir,exist_ok=True)

        with open(report_path,'w') as f:
            json.dump(metrics,f)

        mlflow.log_artifact(report_path)


if __name__ =='__main__':
    load_dotenv()
    mlflow.set_tracking_uri('https://dagshub.com/Krishna72user/ML-Pipeline.mlflow')
    mlflow.set_experiment("ML-Pipeline")
    evaluate()
