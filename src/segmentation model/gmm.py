import matplotlib.pyplot as plt
import numpy as np

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import pandas as pd

import joblib

from sklearn.decomposition import PCA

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

# scaling features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# GMM
gmm = GaussianMixture(
        n_components = 5, 
        covariance_type='full', #shape of matrices
        random_state= 42 # ensures that we get the same results every time, reproducibility
        ).fit(features_scaled)
        

# predicting cluster labels
clusters = gmm.predict(features_scaled)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(features_scaled)

# Create loading matrix
loadings = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=features.columns
)

print(loadings)

#                                     PC1       PC2
#recency                         -0.005380 -0.020309
#monetary                         0.673126 -0.194865
#product_categories_distribution  0.111480  0.635615
#bought_items_number              0.270096  0.551544
#avg_basket_value                 0.673185 -0.194744
#avg_review_score                -0.091188 -0.464201


plt.figure(figsize=(10, 7))
scatter = plt.scatter(
    X_pca[:, 0], X_pca[:, 1],
    c=clusters,
    cmap='tab10',
    s=40,
    alpha=0.8
)

plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.title('Customer Segments Visualized with PCA (GMM Clusters)')
plt.colorbar(scatter, label='Cluster')
print(pca.explained_variance_ratio_)
plt.show()


# adding cluster labels to the dataset
features['cluster'] = clusters

features.to_csv('clustering.csv', index=False) 

# saving the model 
joblib.dump(gmm, "gmm.pkl") 
