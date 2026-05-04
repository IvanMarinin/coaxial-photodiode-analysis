import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


SERVICE_COLUMNS = [
    "filename",
    "power",
    "window_index",
    "begin",
    "end",
]


def load_fft_features(filename="window_fft_features.xlsx"):
    """
    Загрузить таблицу оконных FFT-признаков.
    """
    return pd.read_excel(filename)


def get_feature_columns(data, exclude_reflected=True):
    """
    Получить список признаков для классификации.

    Из анализа исключаются служебные столбцы.
    При exclude_reflected=True дополнительно исключаются признаки
    reflected-канала, чтобы анализировать только visible и infrared.
    """
    feature_columns = [
        column for column in data.columns
        if column not in SERVICE_COLUMNS
    ]

    if exclude_reflected:
        feature_columns = [
            column for column in feature_columns
            if not column.startswith("reflected")
        ]

    return feature_columns


def get_classification_data(data, exclude_reflected=True):
    """
    Подготовить данные для классификации трёх режимов мощности.

    Возвращает:
    X      — матрицу признаков;
    y      — метки классов мощности;
    groups — имена файлов для GroupKFold.
    """
    feature_columns = get_feature_columns(
        data=data,
        exclude_reflected=exclude_reflected,
    )

    X = data[feature_columns]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Мощность переводится в строковый тип, чтобы sklearn
    # воспринимал её как класс, а не как непрерывную величину.
    y = data["power"].astype(str)

    # Группы нужны, чтобы окна одного файла не попадали
    # одновременно в обучающую и тестовую выборки.
    groups = data["filename"]

    return X, y, groups


def get_binary_classification_data(data, exclude_reflected=True):
    """
    Подготовить данные для бинарной классификации:

    1.5 кВт против объединённого класса 2.0–3.5 кВт.
    """
    feature_columns = get_feature_columns(
        data=data,
        exclude_reflected=exclude_reflected,
    )

    X = data[feature_columns]
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    y = np.where(
        data["power"] == 1.5,
        "1.5 кВт",
        "2.0–3.5 кВт",
    )

    groups = data["filename"]

    return X, y, groups


def get_models():
    """
    Создать набор классификаторов для сравнения.

    Для моделей, чувствительных к масштабу признаков,
    используется StandardScaler.
    """
    return {
        "LDA": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(),
        ),

        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000),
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


def get_lda_model():
    """
    Создать LDA-модель.

    Эта модель используется для построения матриц ошибок.
    """
    return make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(),
    )