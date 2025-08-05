import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
import torch
from torch.nn import Linear, ReLU, Sequential
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import BCEWithLogitsLoss
from sklearn.metrics import f1_score
import random

# drop
#'Name': drop
#'Ticket': drop
#'Cabin': drop Has NAN. first alpha

# csv
# PassengerId: csv col1
#'Survived': csv col2

# categorical
# Pclass : 1,2,3
#'Sex': male, female

# continuous
#'Age': has NAN, less than 1
#'SibSp': continuous
#'Parch': continuous
#'Fare': continuous


# 'Embarked': category. NAN drop 2
def dataloader(file_path):
    data = pd.read_csv(file_path)
    return data


def drop_cols(data):
    drop_columns = ["Name", "Cabin", "Ticket", "PassengerId"]
    data.drop(columns=drop_columns, inplace=True)


def drop_rows(data):
    data.dropna(inplace=True)


def normalize_cols(data, scaler, fit=False):
    cols = ["Age", "SibSp", "Parch", "Fare"]
    if fit:
        scaler.fit(data[cols].values)
    data[cols] = scaler.transform(data[cols])


def encode_columns(data, encoder, fit=False, drop=False):
    columns = ["Pclass", "Sex", "Embarked"]
    if fit:
        encoder.fit(data[columns])
    encoded = encoder.transform(data[columns])
    if drop:
        data.drop(columns=columns, inplace=True)
    return encoded


def getx_y(data, scaler, encoder, fit, shuffle=False):
    if shuffle:
        data = data.sample(len(data))
    y_label = "Survived"
    drop_cols(data)
    drop_rows(data)
    y = np.expand_dims(np.array(data[y_label], dtype=np.float32), axis=-1)
    data.drop(columns=[y_label], inplace=True)
    normalize_cols(data, scaler, fit=True)
    encoded_data = encode_columns(data, encoder, fit=fit, drop=True)
    X = np.concat(
        [np.array(data, dtype=np.float32), np.array(encoded_data, dtype=np.float32)],
        axis=1,
    )
    return X, y


def get_nn_model(n_feat):
    model = Sequential(
        Linear(n_feat, 16),
        ReLU(),
        Linear(16, 32),
        ReLU(),
        Linear(32, 16),
        ReLU(),
        Linear(16, 1),
    )
    return model


def pipeline():
    train_path = "train.csv"
    train_data = dataloader(train_path)
    scaler = MinMaxScaler()
    encoder = OneHotEncoder(sparse_output=False)
    X, y = getx_y(train_data, scaler, encoder, fit=True, shuffle=True)
    X_train = X[: int(len(X) * 0.8)]
    y_train = y[: int(len(X) * 0.8)]
    x_val = X[int(len(X) * 0.8) :]
    y_val = y[int(len(X) * 0.8) :]
    n_feat = train_data.shape[-1]
    # test_path = "test.csv"
    # test_data = dataloader(test_path)
    # X_test,y_test = getx_y(train_data,scaler,encoder)

    epochs = 10
    model = get_nn_model(n_feat)
    optimizer = Adam(model.parameters())
    loss_fn = BCEWithLogitsLoss()
    dataset = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    for epoch_id in range(epochs):
        for X_batch, y_batch in dataset:
            optimizer.zero_grad()
            prediction = model(X_batch)
            loss = loss_fn(y_batch, prediction)
            loss.backward()
            optimizer.step()
            print(f"Epoch: {epoch_id+1} Loss: {loss}")

    with torch.no_grad():
        y_pred = model(torch.from_numpy(x_val))
        y_pred = y_pred.numpy().reshape((-1))
        y_pred[y_pred <= 0.5] = 0.0
        y_pred[y_pred > 0.5] = 1.0
        y_val = y_val.reshape((-1))
        metric = f1_score(y_val, y_pred)
        print("F1 Score:", metric)


if __name__ == "__main__":
    pipeline()
