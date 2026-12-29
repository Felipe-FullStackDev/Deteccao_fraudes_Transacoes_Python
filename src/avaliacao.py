import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


def avaliar_modelo(nome, modelo, X_test, y_test):

    predicoes = modelo.predict(X_test)
    probabilidades = modelo.predict_proba(X_test)[:, 1]

    print(f"\n===== {nome} =====")

    print(classification_report(
        y_test,
        predicoes,
        zero_division=0
    ))

    auc = roc_auc_score(y_test, probabilidades)
    ap = average_precision_score(y_test, probabilidades)

    print(f"ROC-AUC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")

    matriz = confusion_matrix(y_test, predicoes)

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(f"Matriz de Confusao - {nome}")
    plt.xlabel("Predicao")
    plt.ylabel("Valor Real")
    plt.tight_layout()
    plt.show()

    return probabilidades


def comparar_modelos(modelos, probabilidades, y_test):

    resultados = []

    for nome in modelos:

        probs = probabilidades[nome]
        predicoes = (probs >= 0.5).astype(int)

        report = classification_report(
            y_test,
            predicoes,
            output_dict=True,
            zero_division=0
        )

        resultados.append({
            "Modelo": nome,
            "Precision": report["1"]["precision"],
            "Recall": report["1"]["recall"],
            "F1-Score": report["1"]["f1-score"],
            "ROC-AUC": roc_auc_score(y_test, probs),
            "Average Precision": average_precision_score(y_test, probs)
        })

    comparacao = pd.DataFrame(resultados)

    print("\n===== COMPARACAO DOS MODELOS =====")
    print(comparacao.to_string(index=False))

    return comparacao


def gerar_curvas(modelos, probabilidades, y_test):

    plt.figure(figsize=(9, 6))

    for nome in modelos:

        probs = probabilidades[nome]

        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)

        plt.plot(
            fpr,
            tpr,
            label=f"{nome} (AUC = {auc:.3f})"
        )

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    plt.title("Comparacao das Curvas ROC")
    plt.xlabel("Taxa de Falsos Positivos")
    plt.ylabel("Taxa de Verdadeiros Positivos")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 6))

    for nome in modelos:

        probs = probabilidades[nome]

        precision, recall, _ = precision_recall_curve(
            y_test,
            probs
        )

        ap = average_precision_score(y_test, probs)

        plt.plot(
            recall,
            precision,
            label=f"{nome} (AP = {ap:.3f})"
        )

    plt.title("Comparacao das Curvas Precision-Recall")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


def avaliar_threshold(probabilidades, y_test, threshold=0.30):

    predicoes = (probabilidades >= threshold).astype(int)

    print(f"\n===== THRESHOLD {threshold} =====")

    print(classification_report(
        y_test,
        predicoes,
        zero_division=0
    ))

    print("Matriz de confusao:")
    print(confusion_matrix(y_test, predicoes))


def avaliar_rf_otimizado(modelo, X_test, y_test):

    predicoes = modelo.predict(X_test)

    print("\n===== RANDOM FOREST OTIMIZADO =====")

    print(classification_report(
        y_test,
        predicoes,
        zero_division=0
    ))