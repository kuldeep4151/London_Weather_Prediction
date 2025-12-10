#%%
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error
import matplotlib.pyplot as plt
# %%
df = pd.read_csv('/Users/kuldeeppatel/Downloads/london_weather_data_1979_to_2023.csv')
df.head()
# %%
df = df.replace(-9999, np.nan)

# %%
#keep rows where quality code is 0

quality_cols = [i for i in df.columns if i.startswith('Q_')]
for qc in quality_cols:
    df=df[df[qc] == 0]

#%%
df.shape
# %%
df = df.drop(columns=quality_cols)

# %%
df.shape

# %%
rename_map = {
    "DATE": "date",

    "TX": "temp_max_c",
    "TN": "temp_min_c",
    "TG": "temp_mean_c",
    "SS": "sunshine_hours",
    "SD": "snow_depth_cm",
    "RR": "precip_mm",
    "QQ": "global_radiation_wm2",
    "PP": "pressure_hpa",
    "HU": "humidity_percent",
    "CC": "cloud_cover_oktas",
}
df = df.rename(columns=rename_map)
# %%
df.head()
# %%
#convert units
df["temp_max_c"] /= 10
df["temp_min_c"] /= 10
df["temp_mean_c"] /= 10
df["sunshine_hours"] /= 10
df["precip_mm"] /= 10
df["pressure_hpa"] /= 10

df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
# %%
df = df.dropna()
# %%
print("1. QC Columns in features:", [i for i in df.columns if "qc" in i.lower()])

print("\n2. Any -9999 left?")
print((df == -9999).sum())

print("\n3. Duplicated rows:")
print(df.duplicated().sum())

print("\n4. Correlation with target:")
print(df.corr(numeric_only=True)["temp_mean_c"].sort_values(ascending=False).head(10))
# %%
#Select features and target
features = [
    "temp_max_c",
    "temp_min_c",
    "sunshine_hours",
    "precip_mm",
    "pressure_hpa",
    "humidity_percent",
    "cloud_cover_oktas"
]

target = "temp_mean_c"
X = df[features].values
y = df[target].values.reshape(-1, 1)

# %%
# Normalize features
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# %%
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# %%
model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1) # why not activation use?
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()
# %%

# Train the model
history = model.fit(X_train, y_train, validation_split=0.2, epochs=100, batch_size=32)

 # %%
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_inv = scaler_y.inverse_transform(y_test)


#%%
mse = mean_squared_error(y_test_inv, y_pred)
mae = mean_absolute_error(y_test_inv, y_pred)
rmse = np.sqrt(mse)

print(f"MSE  (°C²): {mse:.2f}")
print(f"RMSE (°C): {rmse:.2f}")
print("MAE  (°C):", mae)
# %%
model.save("weather_ann_model.keras")
print("Model saved successfully!")


# %%
model_loaded = keras.models.load_model("weather_ann_model.keras")
print("Model loaded successfully!")
# %%
