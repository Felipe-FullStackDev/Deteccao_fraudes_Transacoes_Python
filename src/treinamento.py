from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from xgboost import XGBClassifier


def treinar_modelos(X_train, y_train):

    pipeline_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    pipeline_lr.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )

    rf.fit(X_train, y_train)

    quantidade_0 = (y_train == 0).sum()
    quantidade_1 = (y_train == 1).sum()

    peso_fraude = quantidade_0 / quantidade_1

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=peso_fraude,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    xgb.fit(X_train, y_train)

    modelos = {
        "Regressao Logistica": pipeline_lr,
        "Random Forest": rf,
        "XGBoost": xgb
    }

    return modelos


def otimizar_random_forest(X_train, y_train):

    rf_grid = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    parametros = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10]
    }

    grid_search = GridSearchCV(
        estimator=rf_grid,
        param_grid=parametros,
        scoring="recall",
        cv=3,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\nBusca com Grid")
    print("Melhores parametros:", grid_search.best_params_)
    print("Melhor recall:", grid_search.best_score_)

    return grid_search.best_estimator_