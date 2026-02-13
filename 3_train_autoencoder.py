import numpy as np 
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.callbacks import EarlyStopping 

X_train = np.load("X_train.npy")
print(f"Eğitim verisi yüklendi. {X_train.shape}")

timesteps = X_train.shape[1] 
input_dim = X_train.shape[2]

inputs = Input(shape = (timesteps, input_dim)) 
encoded = LSTM(64, activation="relu", return_sequences = False)(inputs) 
latent = RepeatVector(timesteps)(encoded) 
decoded = LSTM(64, activation="relu", return_sequences = True)(latent)
outputs = TimeDistributed(Dense(1))(decoded) 
autoencoder = Model(inputs, outputs)
autoencoder.compile(optimizer = "adam", loss = "mse")

early_stop = EarlyStopping(monitor = "loss", patience = 5, restore_best_weights = True)

history = autoencoder.fit(
    X_train, X_train, 
    epochs = 50,
    batch_size = 32,
    shuffle = True,
    callbacks = [early_stop]
)

plt.figure()
plt.plot(history.history["loss"], label="Eğitim kaybı")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Eitim Süreci")
plt.legend()
plt.grid(True)
plt.show()

autoencoder.save("lstm_autoencoder.h5")
print("Model başarılı bir şekilde kaydedildi.")
