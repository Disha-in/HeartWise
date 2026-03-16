import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    # loading the dataset from the given path
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully — {df.shape[0]} patients, {df.shape[1]} columns")
    return df


def separate_features_target(df, target_col='RISK_PERCENTAGE'):
    # separating input features (X) and the target variable (y)
    # X contains all 13 patient health parameters
    # y is the heart disease risk percentage we want to predict
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


def scale_target(y):
    # scaling y from 0-100 range to 0-1 range
    # this helps the neural network learn better
    # to get back the actual percentage, just multiply by 100
    y_scaled = y / 100.0
    return y_scaled


def split_data(X, y, test_size=0.15, val_size=0.15, random_state=42):
    # splitting the data into train, validation and test sets
    # train: 70% — model learns from this
    # validation: 15% — used to monitor model during training
    # test: 15% — used only at the end to evaluate final model performance

    # first split off the test set
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # then split the remaining data into train and validation
    # adjusting val size relative to the remaining data
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size_adjusted, random_state=random_state
    )

    print(f"Train size: {X_train.shape[0]} patients")
    print(f"Validation size: {X_val.shape[0]} patients")
    print(f"Test size: {X_test.shape[0]} patients")

    return X_train, X_val, X_test, y_train, y_val, y_test


def standardize_features(X_train, X_val, X_test):
    # standardizing the features so they are all on the same scale
    # we fit the scaler only on training data — never on val or test
    # this is important to avoid data leakage
    # (we can't use information from val/test to scale the training data)
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def preprocess(filepath):
    # this is the main function that runs all preprocessing steps in order
    # call this function from model.py to get the data ready for training

    # step 1 — load data
    df = load_data(filepath)

    # step 2 — separate features and target
    X, y = separate_features_target(df)

    # step 3 — scale target to 0-1 range
    y = scale_target(y)

    # step 4 — split into train, val, test
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # step 5 — standardize features
    X_train, X_val, X_test, scaler = standardize_features(X_train, X_val, X_test)

    print("\nPreprocessing complete!")
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


if __name__ == "__main__":
    # quick test to make sure preprocessing works correctly
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess("data/heart_disease_risk.csv")
    print(f"\nSample y_train values (scaled): {y_train[:5]}")
    print(f"Sample y_train values (original): {y_train[:5] * 100}")