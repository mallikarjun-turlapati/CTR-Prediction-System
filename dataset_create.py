import pandas as pd
import numpy as np

np.random.seed(42)

rows = 100000

data = {
    "age": np.random.randint(18, 65, rows),
    "device_type": np.random.choice(["mobile", "desktop", "tablet"], rows),
    "ad_category": np.random.choice(["tech", "fashion", "sports", "food"], rows),
    "time_of_day": np.random.choice(["morning", "afternoon", "evening", "night"], rows),
    "previous_clicks": np.random.randint(0, 20, rows),
}

df = pd.DataFrame(data)

# Generate probability using weighted formula
prob = (
    0.02 * df["age"] +
    0.3 * (df["device_type"] == "mobile").astype(int) +
    0.2 * (df["previous_clicks"] > 5).astype(int) +
    0.1 * (df["ad_category"] == "tech").astype(int)
)

# Add randomness (important)
prob = prob + np.random.normal(0, 1, rows)

# Convert to probability using sigmoid
prob = 1 / (1 + np.exp(-prob))

df["click"] = (prob > 0.5).astype(int)

df.to_csv("data/ctr_dataset.csv", index=False)

print("New realistic dataset generated.")