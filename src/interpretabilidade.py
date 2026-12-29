import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import shap


def analisar_importancia(rf, X_train):

    importancias = pd.Series(
        rf.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)

    print("\nImportancia das Variaveis")
    print(importancias.head(15))

    plt.figure(figsize=(10, 6))

    importancias.head(15).sort_values().plot(kind="barh")

    plt.title("15 Variaveis Mais Importantes - Random Forest")
    plt.xlabel("Importancia")
    plt.tight_layout()
    plt.show()



def analisar_shap(rf, X_test):

    amostra = X_test.sample(
        n=min(500, len(X_test)),
        random_state=42
    )

    explainer = shap.TreeExplainer(rf)

    shap_values = explainer.shap_values(amostra)

    if isinstance(shap_values, list):
        shap_fraude = shap_values[1]

    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_fraude = shap_values[:, :, 1]

    else:
        shap_fraude = shap_values

    print("\nAnalise SHAP")

    shap.summary_plot(
        shap_fraude,
        amostra,
        feature_names=X_test.columns,
        show=False
    )

    plt.title("Importancia das Variaveis na Deteccao de Fraudes")
    plt.tight_layout()
    plt.show()
