import json

def load_model():

    with open("models/weights.json") as f:

        model = json.load(f)

    return model["w"], model["b"]


def predict_marks(hours):

    w,b = load_model()
    print(f"loaded model parameters : w={w}, b={b}")

    return w*hours+b