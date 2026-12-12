import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score
from ml.data import process_data

def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it."""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and F1.  """

    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions. """

    preds = model.predict(X)
    return preds



def save_model(model, path):
    """ Serializes model to a file. """
    
    with open(path, "wb") as file:
        pickle.dump(model, file)



def load_model(path):
    """ Loads pickle file from `path` and returns it."""

    with open(path, "rb") as file:
        model = pickle.load(file)

    return model


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label, encoder, lb, model
):
    """ Computes the model metrics on a slice of the data specified by a column name and 
    Processes the data using one hot encoding for the categorical features and a
    label binarizer for the labels. This can be used in either training or
    inference/validation. """

    slice_data = data[data[column_name] == slice_value]


    X_slice, y_slice, _, _ = process_data(
        slice_data,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb
    )
    preds = inference(model, X_slice)

    precision, recall, fbeta = compute_model_metrics(y_slice, preds)

    return precision, recall, fbeta
