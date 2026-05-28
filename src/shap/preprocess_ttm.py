import pandas as pd
import numpy as np
import pickle as pkl

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.mixture import GaussianMixture

np.random.seed(0)

# Loading + splitting the data
data = pd.read_csv("/Users/evastahovskaa/llm_xai/clustering.csv", index_col=None)

y = data.pop('cluster')


X_train, X_test, y_train, y_test = train_test_split(data, y, random_state=42)

X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_train.mean())


# Model
gmm_pipeline = Pipeline([('scaler', StandardScaler()),
                        ('gmm', GaussianMixture(
                           n_components=5,
                           covariance_type='full',
                           random_state=42 
                        ))
                        ])
gmm_pipeline.fit(X_train.values)

X_train['y'] = y_train
X_train.to_csv("/Users/evastahovskaa/llm_xai/LLM-based-Explanations/src/TalkToModel-main/data/background_customer.csv")

X_test['y'] = y_test
X_test.to_csv("/Users/evastahovskaa/llm_xai/LLM-based-Explanations/src/TalkToModel-main/data/dataset_customer.csv")
with open("/Users/evastahovskaa/llm_xai/LLM-based-Explanations/src/TalkToModel-main/data/gmm_model.pkl", "wb") as f:
    pkl.dump(gmm_pipeline, f)