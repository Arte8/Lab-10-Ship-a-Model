import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import TARGET, make_station_hours


def split_data(seed):
    data = make_station_hours()
    train, rest = train_test_split(
        data, test_size=0.4, stratify=data[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return train, val, test


def fingerprint(rows):
    hashes = pd.util.hash_pandas_object(rows, index=True)
    return hashlib.sha256(hashes.to_numpy().tobytes()).hexdigest()
