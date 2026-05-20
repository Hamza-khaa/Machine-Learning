# 🤖 Customer Segmentation using K-Means Clustering

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

> An unsupervised machine learning implementation using the K-Means algorithm to discover hidden patterns and segment customers based on behavioral metrics.

---

## 📊 Dataset Documentation

### Overview
* **Dataset Name:** Synthetic Customer Behavioral Data
* **Record Count:** 300 records
* **Type:** Synthetic / Simulated

> 💡 **Note on Unsupervised Learning:** Because K-Means is an unsupervised learning algorithm, this dataset contains **no target labels or "right answers"**. The objective is to find naturally occurring groupings within the data rather than predicting a specific outcome.

### Features

| Feature Name | Meta Name | Description |
| :--- | :--- | :--- |
| `Feature_1` | **Annual Income** | Represents the normalized annual income level of the customer. |
| `Feature_2` | **Spending Score** | A score assigned based on customer purchasing frequency and transaction value. |

---

## 🛠 Data Preprocessing & Mathematical Scaling

### The Scaling Strategy
For this pipeline, **`StandardScaler`** was applied to standardize the raw features to a mean of 0 and a variance of 1.

### Technical Justification
The K-Means algorithm groups data points by calculating the geometric distance between points and their respective cluster centroids. By default, it uses the **Euclidean Distance** formula:

$$d(p, q) = \sqrt{\sum_{i=1}^{n} (q_i - p_i)^2}$$

If features are left unscaled, a feature with a naturally larger numerical range (e.g., Annual Income in thousands) would mathematically dominate the distance calculation over a smaller feature (e.g., Spending Score from 1-100). 

* **Without Scaling:** The algorithm becomes severely biased toward the large-scale variable, essentially treating the smaller-scale variable as noise.
* **With Scaling:** Both features contribute equally to the distance metrics, ensuring mathematically sound and well-balanced clusters.

---

## 🎯 Project Workflow
1. **Exploratory Data Analysis (EDA):** Visualizing the raw distribution of the 300 customer records.
2. **Feature Scaling:** Applying `StandardScaler` to normalize dimensions.
3. **Hyperparameter Tuning:** Utilizing the **Elbow Method** (Within-Cluster Sum of Squares) to determine the optimal number of clusters ($k$).
4. **Model Training:** Initializing and fitting the `KMeans` object to the scaled features.
5. **Cluster Visualization:** Plotting the final segments along with their centroids using `matplotlib`/`seaborn`.

---
