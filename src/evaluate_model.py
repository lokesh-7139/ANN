import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from data_preprocessing import load_and_clean_data, split_features_targets

df = load_and_clean_data("../data/Simulation_Data.xlsx")
X, y = split_features_targets(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = tf.keras.models.load_model("../models/rbwo_ann_model.keras")
scaler_X = joblib.load("../models/scaler_X.pkl")
scaler_y = joblib.load("../models/scaler_y.pkl")

X_test_scaled = scaler_X.transform(X_test)
y_test_scaled = scaler_y.transform(y_test)

loss, mae = model.evaluate(X_test_scaled, y_test_scaled)
print("\nTest Loss:", loss)
print("Test MAE:", mae)

y_pred_scaled = model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_real = scaler_y.inverse_transform(y_test_scaled)

for i in range(len(y_test_real)):
    print("\nActual:", y_test_real[i])
    print("Predicted:", y_pred[i])