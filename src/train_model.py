import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from data_preprocessing import load_and_clean_data, split_features_targets

layers = tf.keras.layers
models = tf.keras.models
regularizers = tf.keras.regularizers

df = load_and_clean_data("../data/Simulation_Data.xlsx")
X, y = split_features_targets(df)

print("Dataset shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

model = models.Sequential([
    layers.Dense(
        32,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001),
        input_shape=(X_train.shape[1],)
    ),
    layers.Dense(
        16,
        activation='relu',
        kernel_regularizer=regularizers.l2(0.001)
    ),
    layers.Dense(2)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,              
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,               
    batch_size=8,
    verbose=1,
    callbacks=[early_stop]
)

loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss: {loss:.4f}")
print(f"Test MAE: {mae:.4f}")


model.save("../models/rbwo_ann_model.keras")

joblib.dump(scaler_X, "../models/scaler_X.pkl")
joblib.dump(scaler_y, "../models/scaler_y.pkl")

print("\n Model and scalers saved!")