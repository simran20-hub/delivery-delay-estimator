import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("merged_data.csv")

# ===== SELECT FEATURES =====
FEATURES = [
    "days_for_shipping_(real)",
    "days_for_shipment_(scheduled)",
    "windspeed_max",
    "latitude",
    "longitude",
    "customer_zipcode",
    "benefit_per_order",
    "order_profit_per_order",
    "precipitation_sum",
    "order_item_profit_ratio",
    "order_item_total"
]

# TARGETS 
TARGET_CLASS = "late_delivery_risk"
TARGET_REG = "order_profit_per_order"  # change if needed

# DATA
X = df[FEATURES]
y_class = df[TARGET_CLASS]
y_reg = df[TARGET_REG]

# SPLIT 
X_train, X_test, y_class_train, y_class_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

_, _, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

#  MODEL
clf = RandomForestClassifier(n_estimators=20, max_depth=10, n_jobs=-1)
reg = RandomForestRegressor(n_estimators=20, max_depth=10, n_jobs=-1)

print("🚀 Training started...")

clf.fit(X_train, y_class_train)
reg.fit(X_train, y_reg_train)

print("✅ Training completed")

joblib.dump({
    "classifier": clf,
    "regressor": reg,
    "features": FEATURES
}, "model_clean.pkl")

print(" Model saved")