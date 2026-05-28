import matplotlib.pyplot as plt
import numpy as np

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import pandas as pd

import joblib

import shap

customer_level_table = pd.read_csv('/Users/evastahovskaa/llm_xai/customer_level_table.csv')

# selecting numerical features for clustering
features = customer_level_table[[
    'recency',
    'monetary',
    'product_categories_distribution',
    'bought_items_number',
    'avg_basket_value',
    'avg_review_score'
]]


# removing missing values
features = features.dropna()

# list of feature names
feature_names = features.columns.tolist()


# X: scaled feature matrix (same used for GMM)
scaler = StandardScaler()
X = scaler.fit_transform(features)


# gmm: trained GaussianMixture model
gmm = GaussianMixture(
        n_components = 5, 
        covariance_type='full', #shape of matrices
        random_state= 42 # ensures that we get the same results every time, reproducibility
        ).fit(X)


# Define prediction function for SHAP
f = lambda x: gmm.predict_proba(x)

# Choose background dataset (small random sample)
background = X[np.random.choice(X.shape[0], 50, replace=False)]

# Create KernelSHAP explainer
explainer = shap.KernelExplainer(f, background, link="logit")

# Select a customer to explain
customer = X[100:101]

# Compute SHAP values
shap_values = explainer.shap_values(customer)

# Assigned cluster
cluster = gmm.predict(customer)[0]

print(f"Assigned cluster: {cluster}")

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[0, :, cluster],
        base_values=explainer.expected_value[cluster],
        data=customer[0],
        feature_names=feature_names
    )
)
plt.show()


