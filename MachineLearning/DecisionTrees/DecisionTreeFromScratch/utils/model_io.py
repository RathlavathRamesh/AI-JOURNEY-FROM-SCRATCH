import pickle
import os


def save_model(model, filepath):
    """
    Save a trained model to disk.

    Parameters
    ----------
    model : object
        Trained DecisionTreeClassifier

    filepath : str
        Destination path
    """

    # Create folder if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "wb") as file:
        pickle.dump(model, file)

    print(f"Model saved to {filepath}")


def load_model(filepath):
    """
    Load a saved model from disk.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    Loaded model
    """

    with open(filepath, "rb") as file:
        model = pickle.load(file)

    print(f"Model loaded from {filepath}")

    return model