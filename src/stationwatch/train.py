from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET


def fit_model(config, rows, baseline=False):
    if baseline:
        model = DummyClassifier(strategy="most_frequent")
    elif config.model_type == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.logistic_c, max_iter=2000, random_state=config.seed
            ),
        )
    else:
        model = RandomForestClassifier(
            n_estimators=config.forest_n_estimators,
            max_depth=config.forest_max_depth,
            random_state=config.seed,
            n_jobs=1,
        )
    return model.fit(rows[FEATURES], rows[TARGET])


def metrics(model, rows, threshold=0.5):
    y = rows[TARGET]
    p = model.predict_proba(rows[FEATURES])[:, 1]
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        roc_auc=roc_auc_score(y, p),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )
