import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


INPUT_FILE = "window_features.xlsx"


SERVICE_COLUMNS = [
    "filename",
    "power",
    "h_i",
    "defect_label",
    "window_index",
    "begin",
    "end",
]


def load_window_features(filename=INPUT_FILE):
    """
    Загрузить таблицу оконных признаков.
    """
    return pd.read_excel(filename)


def get_feature_columns(data, exclude_reflected=True):
    """
    Получить список признаков для регрессии.

    Из признаков исключаются служебные столбцы, power и h_i.
    При exclude_reflected=True дополнительно исключаются признаки,
    связанные с reflected-каналом.
    """
    feature_columns = [
        column for column in data.columns
        if column not in SERVICE_COLUMNS
    ]

    if exclude_reflected:
        feature_columns = [
            column for column in feature_columns
            if not column.startswith("reflected")
            and "_reflected" not in column
        ]

    return feature_columns


def get_regression_data(data, exclude_reflected=True):
    """
    Подготовить данные для регрессии h_i.
    """
    feature_columns = get_feature_columns(
        data=data,
        exclude_reflected=exclude_reflected,
    )

    X = data[feature_columns]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = data["h_i"].astype(float)

    return X, y, feature_columns


def get_regression_models():
    """
    Создать набор регрессионных моделей.
    """
    return {
        "LinearRegression": make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),

        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),

        "Lasso": make_pipeline(
            StandardScaler(),
            Lasso(alpha=0.01, max_iter=10000),
        ),

        "SVR_RBF": make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=1.0, gamma="scale"),
        ),

        "kNN_5": make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=5),
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
        ),

        "GradientBoosting": GradientBoostingRegressor(
            random_state=42,
        ),
    }


def get_regression_model_by_name(model_name):
    """
    Получить одну регрессионную модель по имени.
    """
    models = get_regression_models()

    if model_name not in models:
        raise ValueError(f"Unknown model name: {model_name}")

    return models[model_name]