import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 

np.random.seed(42)
t = np.arange(0, 1000)

data = np.sin(0.02*t) + 0.1 * np.random.normal(size = len(t))

data[200:210] += 2 
data[500:510] -= 3 
data[800:805] += 1.5 

df = pd.DataFrame({
    "timestamp":pd.date_range(start="2026-01-01", periods=len(t), freq="H"), 
    "value": data 
})

print(df.head())

df.to_csv("synthetic_series.csv", index=False)

plt.figure()
plt.plot(df["timestamp"], df["value"], label="Veri")
plt.title("Sentetik zaman serisi (3 adet anomali içeriyor)")
plt.xlabel("Zaman")
plt.ylabel("Değer")
plt.grid(True)
plt.legend()
plt.show()
