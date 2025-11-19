
import joblib
import pandas as pd

def load_model():
    return joblib.load("model.joblib")

def predict(data, model=load_model()):
    # data: dict ou DataFrame com colunas de FEATURES
    X = pd.DataFrame(data)
    return model.predict(X).tolist()
