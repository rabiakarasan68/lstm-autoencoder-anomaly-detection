import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler 

df = pd.read_csv("synthetic_series.csv")
values = df["value"].values.reshape(-1, 1) 

scaler = MinMaxScaler()
values_scaled = scaler.fit_transform(values) 

joblib.dump(scaler, "scaler.save")

def create_sliding_window(data, window_size):
    X = []
    for i in range(len(data) - window_size + 1):
        X.append(data[i : i + window_size])
    return np.array(X)

WINDOW_SIZE = 10
X = create_sliding_window(values_scaled, WINDOW_SIZE) 

X = X.reshape((X.shape[0], X.shape[1], 1)) 

np.save("X_train.npy", X) 
