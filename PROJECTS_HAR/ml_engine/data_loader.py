import pandas as pd
import os


def load_har_dataset(base_path):

    train_path = os.path.join(base_path, "train")
    test_path = os.path.join(base_path, "test")

    # Load feature names
    features = pd.read_csv(
        os.path.join(base_path, "features.txt"),
        sep=r"\s+",
        header=None
    )

    feature_names = features[1].tolist()

    # Load training data
    X_train = pd.read_csv(
        os.path.join(train_path, "X_train.txt"),
        sep=r"\s+",
        header=None
    )

    y_train = pd.read_csv(
        os.path.join(train_path, "y_train.txt"),
        header=None,
        names=["activity"]
    )

    # Load testing data
    X_test = pd.read_csv(
        os.path.join(test_path, "X_test.txt"),
        sep=r"\s+",
        header=None
    )

    y_test = pd.read_csv(
        os.path.join(test_path, "y_test.txt"),
        header=None,
        names=["activity"]
    )

    # Assign feature names
    X_train.columns = feature_names
    X_test.columns = feature_names

    # Efficient merge
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    # Combine full dataset
    full_dataset = pd.concat([train_df, test_df], ignore_index=True)

    return full_dataset