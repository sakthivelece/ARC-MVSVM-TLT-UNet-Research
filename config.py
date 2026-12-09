from pathlib import Path

SEED = 42
SOIL_FILE = "soil_fertility.csv"
WEATHER_FILE = "madurai_weather.csv"
OUTPUT_DIR = Path("results")
SOIL_FEATURES = [
    "N_kg_ha", "P_kg_ha", "K_kg_ha", "pH", "EC_dS_m", "OC_percent",
    "S_mg_kg", "Zn_mg_kg", "Fe_mg_kg", "Cu_mg_kg", "Mn_mg_kg", "B_mg_kg"
]
SOIL_LABEL = "Fertility_Label"
WEATHER_FEATURES = [
    "Temperature_C", "Relative_Humidity_percent", "Rainfall_mm",
    "Atmospheric_Pressure_hPa", "Wind_Speed_m_s"
]
WEATHER_TARGETS = [
    "Temperature_C", "Relative_Humidity_percent", "Rainfall_mm"
]
WEATHER_TIME = "Timestamp"
LOOKBACK = 48
HORIZON = 24
TRAIN_RATIO = 0.70
VAL_RATIO_WITHIN_TRAIN = 0.20
