import numpy as np

from sklearn.model_selection import train_test_split


def preparar_dados(df):

    df = df.copy()

    df["Amount_log"] = np.log1p(df["Amount"])
    df = df.drop(columns=["Amount"])

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )

    print("\nTreino")
    print(y_train.value_counts(normalize=True))

    print("\nTeste")
    print(y_test.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test