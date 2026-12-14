from __future__  import annotations

from collections.abc import Sequence as AbcSequence

def _prefix_len(a: AbcSequence[int], b: AbcSequence[int]) -> int:
    n = 0
    m = min(len(a),len(b))
    while n < m and a[n] == b[n]:
        n+=1
    return n

class _RadixNode:
    __slots__ = {"children", "parent", "key", "value", "ref_count"}

    def __init__(
        self,
        *,
        parent: _RadixNode | None = None,
        key: tuple[int, ...] = (),
        value:tuple[int, ...] = (),
        ref_count: int = 0,
    ) -> None:
        self.children: dict[int, _RadixNode] = {}
        self.parent = parent
        self.key = key
        self.value = value
        self.ref_count = ref_count


class RadixTree:
    def __init__(self):
        self.root = _RadixNode(ref_count=1)

    def _add(self, org_node: _RadixNode, key: tuple[int, ...], value: tuple[int, ...]) -> _RadixNode:
        new_node = _RadixNode(parent=org_node, key=key, value=value)
        org_node.children[key[0]] = new_node
        return new_node

    def _split(self, org_node: _RadixNode, split_at: int) -> _RadixNode:
        new_node = _RadixNode(
            parent=org_node.parent,
            key=org_node.key[:split_at],
            value=org_node.value[:split_at],
            ref_count=org_node.ref_count,
        )
        new_node.children[org_node.key[split_at]] = org_node
        org_node.parent = new_node
        org_node.key = org_node.key[split_at:]
        org_node.value = org_node.value[split_at:]
        if new_node.parent and new_node.key:
            new_node.parent.children[new_node.key[0]] = new_node
        return new_node

    def insert(self, key: list[int], value: list[int]) -> _RadixNode:
        node = self.root
        while key:
            child_key = key[0]
            child = node.children.get(child_key)
            if child is None:
                return self._add(node, key=tuple(key), value=tuple(value))
            prefix_len = _prefix_len(child.key, key)
            key = key[prefix_len:]
            value = value[prefix_len:]
            if prefix_len < len(child.key):
                node = self._split(child, prefix_len)
                if not key:
                    return node
                return self._add(node, key=tuple(key), value=tuple(value))
            node = child
        return node

    def match_prefix(self, key: list[int]) -> tuple[list[int], _RadixNode]:
        node = self.root
        values: list[int] = []
        while key:
            child_key = key[0]
            child = node.children.get(child_key)
            if child is None:
                break
            prefix_len = _prefix_len(child.key, key)
            if prefix_len < len(child.key):
                new_node = self._split(child, prefix_len)
                values.extend(new_node.value)
                return values, new_node

            values.extend(child.value)

            node = child
            key = key[prefix_len:]
        return values, node

    def inc_ref(self, node: _RadixNode) -> None:
        while node is not self.root:
            node.ref_count += 1
            node = node.parent or self.root

    def dec_ref(self, node: _RadixNode) -> None:
           while node is not self.root:
               node.ref_count -= 1
               node = node.parent or self.root