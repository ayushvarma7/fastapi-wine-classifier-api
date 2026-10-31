from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# The raw sklearn name "od280/od315_of_diluted_wines" is not a valid Python
# identifier, so it is renamed here and in the API schema.
FEATURE_NAMES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]

CLASS_NAMES = ["cultivar_0", "cultivar_1", "cultivar_2"]


def load_data():
    """
    Load the Wine dataset and return the features and target values.
    Returns:
        X (numpy.ndarray): The 13 chemical features of each wine sample.
        y (numpy.ndarray): The cultivar (class 0, 1 or 2) of each sample.
    """
    wine = load_wine()
    X = wine.data
    y = wine.target
    return X, y


def split_data(X, y):
    """
    Split the data into training and testing sets.
    The split is stratified so every cultivar appears in both sets in the same proportion.
    Args:
        X (numpy.ndarray): The features of the dataset.
        y (numpy.ndarray): The target values of the dataset.
    Returns:
        X_train, X_test, y_train, y_test (tuple): The split dataset.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=12, stratify=y
    )
    return X_train, X_test, y_train, y_test
