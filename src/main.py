from exploracao import explorar_dados
from preprocessamento import preparar_dados

from treinamento import (
    treinar_modelos,
    otimizar_random_forest
)

from avaliacao import (
    avaliar_modelo,
    comparar_modelos,
    gerar_curvas,
    avaliar_threshold,
    avaliar_rf_otimizado
)

from interpretabilidade import (
    analisar_importancia,
    analisar_shap
)


df = explorar_dados()

X_train, X_test, y_train, y_test = preparar_dados(df)

modelos = treinar_modelos(X_train, y_train)

probabilidades = {}

for nome, modelo in modelos.items():

    probabilidades[nome] = avaliar_modelo(
        nome,
        modelo,
        X_test,
        y_test
    )


melhor_rf = otimizar_random_forest(X_train, y_train)

avaliar_rf_otimizado(
    melhor_rf,
    X_test,
    y_test
)

modelos["Random Forest Otimizado"] = melhor_rf

probabilidades["Random Forest Otimizado"] = (
    melhor_rf.predict_proba(X_test)[:, 1]
)


comparar_modelos(
    modelos,
    probabilidades,
    y_test
)

gerar_curvas(
    modelos,
    probabilidades,
    y_test
)


avaliar_threshold(
    probabilidades["XGBoost"],
    y_test,
    
    threshold=0.30
)


analisar_importancia(
    modelos["Random Forest"],
    X_train
)

analisar_shap(
    modelos["Random Forest"],
    X_test
)

print("\nProjeto finalizado!")