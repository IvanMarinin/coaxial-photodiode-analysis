import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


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


def get_feature_columns(data, exclude_reflected=False):
    """
    Получить список признаков для обучения.

    Из признаков исключаются служебные столбцы, power и h_i.
    При exclude_reflected=True дополнительно исключаются все признаки
    reflected-канала.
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


def get_classification_data(data):
    """
    Подготовить данные для бинарной классификации неполного проплавления.

    Классы:
    - full_penetration — полное проплавление;
    - incomplete_penetration — неполное проплавление.
    """
    feature_columns = get_feature_columns(data)

    X = data[feature_columns]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = data["defect_label"].astype(str)

    return X, y, feature_columns


def get_models():
    """
    Создать набор классификаторов для сравнения.
    """
    return {
        "LDA": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        ),

        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000),
        ),

        "SVM_linear": make_pipeline(
            StandardScaler(),
            SVC(kernel="linear", C=1),
        ),

        "SVM_RBF": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1, gamma="scale"),
        ),

        "kNN_5": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5),
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
        ),

        "GradientBoosting": GradientBoostingClassifier(
            random_state=42,
        ),
    }


def get_model_by_name(model_name):
    """
    Получить одну модель по имени.
    """
    models = get_models()

    if model_name not in models:
        raise ValueError(f"Unknown model name: {model_name}")

    return models[model_name]