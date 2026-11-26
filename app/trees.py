"""整数回归树: 求值、阈值收集与结构校验。

分裂规则: feature 值 <= threshold 走 left, 否则走 right。
所有阈值与叶值在模型层强制为整数, 因此单棵树的输出是整数,
原估重 (各树输出之和) 也是整数。
"""

from __future__ import annotations

from collections.abc import Mapping

from app.models import MAX_TREE_NODES, Node


class TreeFeatureError(ValueError):
    """树引用了特征向量中不存在的特征。"""


def count_nodes(node: Node) -> int:
    if node.value is not None:
        return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)  # type: ignore[arg-type]


def validate_tree(node: Node, depth: int = 1) -> None:
    if depth > 200:
        raise ValueError("树深度超过 200 层限制")
    if node.value is not None:
        return
    validate_tree(node.left, depth + 1)  # type: ignore[arg-type]
    validate_tree(node.right, depth + 1)  # type: ignore[arg-type]


def evaluate(node: Node, features: Mapping[str, Union[int, float]]) -> int:
    """对单棵树求值, 返回整数叶值。"""
    cur = node
    while cur.value is None:
        fname = cur.feature
        if fname not in features:
            raise TreeFeatureError(f"特征 {fname!r} 缺失, 无法评估回归树")
        if features[fname] <= cur.threshold:  # type: ignore[operator]
            cur = cur.left  # type: ignore[assignment]
        else:
            cur = cur.right  # type: ignore[assignment]
    return cur.value  # type: ignore[return-value]


def evaluate_forest(
    trees: list[Node], features: Mapping[str, Union[int, float]]
) -> int:
    """原估重: 各树命中叶值之和。"""
    return sum(evaluate(t, features) for t in trees)


def collect_moisture_thresholds(node: Node, moisture_feature: str) -> set[int]:
    """收集树上所有作用于含水率特征的分裂阈值。"""
    out: set[int] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.value is not None:
            continue
        if cur.feature == moisture_feature:
            out.add(cur.threshold)  # type: ignore[arg-type]
        stack.append(cur.left)  # type: ignore[arg-type]
        stack.append(cur.right)  # type: ignore[arg-type]
    return out


def validate_forest(trees: list[Node]) -> None:
    total = 0
    for t in trees:
        validate_tree(t)
        total += count_nodes(t)
    if total > MAX_TREE_NODES:
        raise ValueError(
            f"全部树的节点总数 {total} 超过上限 {MAX_TREE_NODES}"
        )
