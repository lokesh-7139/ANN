import numpy as np
import joblib
import tensorflow as tf

model = tf.keras.models.load_model("../models/rbwo_ann_model.keras")
scaler_X = joblib.load("../models/scaler_X.pkl")
scaler_y = joblib.load("../models/scaler_y.pkl")

def predict(params):
    x = np.array(params).reshape(1, -1)
    x_scaled = scaler_X.transform(x)

    y_scaled = model.predict(x_scaled)
    y = scaler_y.inverse_transform(y_scaled)

    power, freq = y[0]
    return power, freq


samples = [
    [25.5, 60, 0.65, 65, 90, 33, 70, 41],
    [23.5, 60, 0.70, 65, 90, 33, 70, 41],
    [23.5, 60, 0.65, 79, 90, 33, 70, 41],
    [23.5, 60, 0.65, 66, 93, 33, 70, 41],
    [23.5, 60, 0.65, 66, 90, 36, 70, 41],
    [23.5, 60, 0.65, 70, 93, 33, 70, 41],
    [23.5, 60, 0.65, 70, 91, 34, 74, 41],
    [23.5, 60, 0.65, 75, 92, 33, 70, 41],
    [23.5, 60, 0.65, 79, 91, 33, 70, 41],
    [23.5, 60, 0.65, 65, 90, 33, 70, 35],
    [23.5, 60, 0.65, 70, 91, 34, 71, 39],
    [24.5, 65, 0.65, 70, 91, 34, 71, 39]
]

for sample in samples:
  power, freq = predict(sample)
  print("\nPredicted Power:", power)
  print("Predicted Frequency:", freq)

