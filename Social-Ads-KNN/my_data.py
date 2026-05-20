import pandas as pd
import numpy as np

# Set seed for consistent results across all students
np.random.seed(42)

# Generate 300 records as required by the manual
n_samples = 300
user_ids = np.random.randint(15000000, 15999999, n_samples)
gender = np.random.choice(['Male', 'Female'], n_samples)
ages = np.random.randint(18, 60, n_samples)
salaries = np.random.randint(20000, 150000, n_samples)

# Logical target: Younger people with low salaries don't buy (0)
# Older people with high salaries usually buy (1)
purchased = []
for i in range(n_samples):
    score = (ages[i] / 60) + (salaries[i] / 150000)
    # Add a bit of noise so it's a realistic ML problem
    purchased.append(1 if score + np.random.normal(0, 0.1) > 1.0 else 0)

df = pd.DataFrame({
    'User ID': user_ids,
    'Gender': gender,
    'Age': ages,
    'EstimatedSalary': salaries,
    'Purchased': purchased
})

df.to_csv('social_ads.csv', index=False)
print("'social_ads.csv' created successfully with 300 records!")