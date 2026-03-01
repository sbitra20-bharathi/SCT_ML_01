import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# AUTOMATIC DATASET CREATION
# -----------------------------
np.random.seed(42)
n = 50

data = {
    "SquareFeet": np.random.randint(500, 3000, n),
    "Bedrooms": np.random.randint(1, 6, n),
    "Bathrooms": np.random.randint(1, 4, n)
}

df = pd.DataFrame(data)

# Price calculation (synthetic formula)
df["Price"] = (
    df["SquareFeet"] * 300 +
    df["Bedrooms"] * 50000 +
    df["Bathrooms"] * 30000
)

# -----------------------------
# FEATURES & TARGET
# -----------------------------
X = df[["SquareFeet", "Bedrooms", "Bathrooms"]]
y = df["Price"]

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# USER INPUT
# -----------------------------
sqft = int(input("Enter Square Feet: "))
bed = int(input("Enter Number of Bedrooms: "))
bath = int(input("Enter Number of Bathrooms: "))

predicted_price = model.predict([[sqft, bed, bath]])
print(f"\nPredicted House Price: ₹{predicted_price[0]:,.2f}")

# -----------------------------
# GRAPHICAL REPRESENTATION
# -----------------------------
plt.scatter(df["SquareFeet"], y, color="blue", label="Actual Prices")
plt.plot(df["SquareFeet"], model.predict(X), color="red", label="Regression Line")
plt.xlabel("Square Feet")
plt.ylabel("House Price")
plt.title("House Price Prediction using Linear Regression")
plt.legend()
plt.show()