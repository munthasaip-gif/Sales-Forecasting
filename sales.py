import numpy as np
from sklearn.linear_model import LinearRegression

# Sales data
months = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
sales = np.array([100, 120, 140, 160, 180, 200])

# Train model
model = LinearRegression()
model.fit(months, sales)

# Predict next month sales
next_month = np.array([[7]])
prediction = model.predict(next_month)

print("Sales Data:")
for i in range(len(sales)):
    print(f"Month {i+1}: {sales[i]}")

print("\nPredicted Sales for Month 7:", round(prediction[0], 2))