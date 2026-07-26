from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier as SkDecisionTree

from utils.preprocessing import load_iris_dataset

from utils.metrics import accuracy_score

from models.decision_tree import DecisionTreeClassifier
from utils.model_io import save_model
from utils.visualization import print_tree


X, y = load_iris_dataset()

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42
)

# Our Model

model = DecisionTreeClassifier()

model.fit(
    X_train,
    y_train
)

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Our Accuracy :", accuracy)


# Sklearn Model

sk_model = SkDecisionTree(
    random_state=42
)

sk_model.fit(
    X_train,
    y_train
)

sk_predictions = sk_model.predict(
    X_test
)

sk_accuracy = accuracy_score(
    y_test,
    sk_predictions
)

print("Sklearn Accuracy :", sk_accuracy)



save_model(
    model,
    "saved_models/decision_tree.pkl"
)
print("Model saved to saved_models/decision_tree.pkl")



print_tree(model.root)