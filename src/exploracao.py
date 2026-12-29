import os
import pandas as pd


def explorar_dados():

    caminho = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "creditcard.csv"
    )

    df = pd.read_csv(caminho)

    print(df.head())

    print("\nDimensões")
    print(df.shape)

    print("\nInformações")
    df.info()

    print("\nValores Ausentes")
    print(df.isnull().sum())

    print("\nDistribuição das Classes")
    print(df["Class"].value_counts(normalize=True))

    return df