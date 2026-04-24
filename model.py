import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv("data.csv", encoding='latin1')
print("CSV loaded successfully")

# Drop unnecessary columns
df = df.drop(['area_type', 'availability', 'society', 'balcony'], axis=1, errors='ignore')
df = df.dropna()

# Convert size to BHK
df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
df = df.drop('size', axis=1)

# Convert sqft range to number
def convert_sqft(x):
    try:
        if '-' in str(x):
            a, b = x.split('-')
            return (float(a) + float(b)) / 2
        return float(x)
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft)
df = df.dropna()

# Price per sqft
df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']

# Clean location
df['location'] = df['location'].apply(lambda x: x.strip())

location_count = df['location'].value_counts()
location_less_10 = location_count[location_count <= 10]

df['location'] = df['location'].apply(
    lambda x: 'other' if x in location_less_10 else x
)

# Remove unrealistic entries
df = df[df['total_sqft'] / df['bhk'] >= 300]

# Remove outliers per location
def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.price_per_sqft)
        st = np.std(subdf.price_per_sqft)
        reduced_df = subdf[
            (subdf.price_per_sqft > (m - st)) &
            (subdf.price_per_sqft <= (m + st))
        ]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out

df = remove_pps_outliers(df)

# One-hot encoding
df = pd.get_dummies(df, columns=['location'], drop_first=True)

# Features & target
X = df.drop('price', axis=1)
y = df['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (better than LinearRegression)
model = Lasso(alpha=0.1)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

# Cross-validation
scores = cross_val_score(model, X, y, cv=5)
print("Cross-validation score:", np.mean(scores))

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save columns
with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns, f)

print("Model and columns saved successfully!")