import matplotlib.pyplot as plt
import numpy as np

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import pandas as pd

customer_level_table = pd.read_csv('/Users/evastahovskaa/llm_xai/customer_level_table.csv')

# selecting numerical features for clustering
features = customer_level_table[[
    'recency',
    'frequency',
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

# computing BIC for GMM

n_components = np.arange(1, 21) # testing different number of clusters to compute BIC
models = [ # array of models with different number of clusters
    GaussianMixture(
        n_components = n, # number of clusters
        covariance_type='full', #shape of matrices
        random_state= 42 # ensures that we get the same results every time, reproducibility
        ).fit(features_scaled)
        
        for n in n_components
]

plt.plot(n_components, [m.bic(features_scaled) for m in models], label='BIC')
plt.legend(loc='best')
plt.xlabel('Number of Components')
plt.ylabel('BIC')
#plt.show()



# GMM
gmm = GaussianMixture(
        n_components = 5, 
        covariance_type='full', #shape of matrices
        random_state= 42 # ensures that we get the same results every time, reproducibility
        ).fit(features_scaled)
        
# Predicting cluster labels
clusters = gmm.predict(features_scaled)

# Adding cluster labels to the dataset
features['cluster'] = clusters

print(features.head(100))
features.to_csv('clustering.csv', index=False) 