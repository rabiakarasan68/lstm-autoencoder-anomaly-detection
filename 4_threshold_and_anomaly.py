import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import joblib 

model = load_model("lstm_autoencoder.h5", compile = False)

scaler = joblib.load("scaler.save")

df = pd.read_csv("synthetic_series.csv") 
values = df["value"].values.reshape(-1, 1)

values_scaled = scaler.transform(values)

def create_sliding_windows(data, window_size):
    X = []
    for i in range(len(data) - window_size + 1):
        X.append(data[i:i+window_size])
    return np.array(X)

WINDOW_SIZE = 10

X_all = create_sliding_windows(values_scaled, WINDOW_SIZE)
X_all = X_all.reshape((X_all.shape[0], X_all.shape[1], 1))

X_pred = model.predict(X_all)

mse_list = np.mean(np.square(X_all - X_pred), axis = (1,2))

threshold = np.percentile(mse_list, 95)
print(f"Belirlenen eşik değeri: {threshold}")

anomalies = mse_list > threshold

df_result = df.iloc[WINDOW_SIZE - 1:].copy()
df_result["reconstruction_error"] = mse_list
df_result["anomaly"] = anomalies

df_result.to_csv("anomaly_results.csv", index = False)
print("Anomali sonuçları kaydedildi.")

plt.figure()
plt.plot(df_result["timestamp"], df_result["value"], label = "Veri")

plt.scatter(df_result[df_result["anomaly"]]["timestamp"],
            df_result[df_result["anomaly"]]["value"],
            color = "red", label = "Anomali", s = 20)

plt.title("Zaman serisi ve tespit edilen anomaliler")
plt.xlabel("Zaman")
plt.ylabel("Değer")
plt.grid(True)
plt.tight_layout()
plt.show()
