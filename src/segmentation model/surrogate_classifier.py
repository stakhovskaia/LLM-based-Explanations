import xgboost
from xgboost import XGBClassifier
from gmm import features_scaled
from gmm import clusters
from gmm import features

import shap


clf = XGBClassifier(
    objective='multi:softprob',
    num_class=5,
    random_state=42
)

clf.fit(features_scaled, clusters)


explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(features_scaled)

for i in range(5):

    print(f"\nCluster {i}")

    shap.summary_plot(
        shap_values[:, :, i],
        features_scaled,
        feature_names=features.columns,
        plot_type='bar'
    )


    