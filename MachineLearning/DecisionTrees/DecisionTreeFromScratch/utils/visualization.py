def print_tree(node, depth=0):
    """
    Print the decision tree in a readable format.
    """

    indent = "    " * depth

    if node.value is not None:
        print(f"{indent}Predict -> {node.value}")
        return

    print(
        f"{indent}Feature[{node.feature}] <= {node.threshold:.2f}"
    )

    print(f"{indent}├── True")

    print_tree(
        node.left,
        depth + 1
    )

    print(f"{indent}└── False")

    print_tree(
        node.right,
        depth + 1
    )
    #array(['setosa', 'versicolor', 'virginica']
    
    
#                      train.py
#                      │
#                      ▼
#             DecisionTree.fit()
#                      │
#                      ▼
#                build_tree()
#                      │
#                      ▼
#           Trained Decision Tree
#                      │
#                      ▼
#         save_model() → decision_tree.pkl
#                      │
#      ┌───────────────┴───────────────┐
#      ▼                               ▼
# predict.py                      app.py
#      │                               │
#      ▼                               ▼
# load_model()                  load_model()
#      │                               │
#      ▼                               ▼
#  model.predict()              User Input
#      │                               │
#      └───────────────┬───────────────┘
#                      ▼
#               Prediction Result