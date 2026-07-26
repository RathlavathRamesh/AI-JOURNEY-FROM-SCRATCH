from graphviz import Digraph


def build_graph(node, graph=None, node_id=0):
    """
    Recursively build a Graphviz tree.
    """

    if graph is None:
        graph = Digraph("DecisionTree")
        graph.attr("node",
                   shape="box",
                   style="filled",
                   color="lightblue2",
                   fontname="Helvetica")

    current = str(node_id)

    # ------------------------
    # Leaf
    # ------------------------

    if node.value is not None:

        graph.node(
            current,
            f"Predict\nClass = {node.value}",
            fillcolor="lightgreen"
        )

        return graph, node_id

    # ------------------------
    # Decision Node
    # ------------------------

    graph.node(
        current,
        f"Feature[{node.feature}]\n<= {node.threshold:.2f}"
    )

    left_id = node_id + 1

    graph.edge(current,
               str(left_id),
               label="True")

    graph, last = build_graph(
        node.left,
        graph,
        left_id
    )

    right_id = last + 1

    graph.edge(current,
               str(right_id),
               label="False")

    graph, last = build_graph(
        node.right,
        graph,
        right_id
    )

    return graph, last


def visualize_tree(root):

    graph, _ = build_graph(root)

    return graph