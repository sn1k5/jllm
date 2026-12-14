from __future__ import annotations

from typing import TYPE_CHECKING

from .hash_utils import compute_block_hash
from .radix_tree import RadixTree, _RadixNode

if TYPE_CHECKING:
    from ..pool import BlockPool
    from ..sequence import Sequence


class RadixPrefixIndexer:
    def __init__(self) -> None:
        self.tree = RadixTree()
        self._pinned_node_by_seq: dict[int, _RadixNode] = {} # seq对应的持有引用计数的节点
        self._block_to_node: dict[int, _RadixNode] = {}

    def _compute_block_hashes(self, seq: Sequence, num_blocks: int) -> list[int]:
        prev_hash = -1
        hashes: list[int] = []
        for i in range(num_blocks):
            prev_hash = compute_block_hash(seq.block_token_ids(i), prev_hash)
            hashes.append(prev_hash)
        return hashes

    def _reindex_changed_nodes(self, returned_node: _RadixNode) -> None:
        for changed_node in (returned_node, returned_node.parent):
            if changed_node is not None and changed_node.parent is not None:
                for block_id in changed_node.value:
                    self._block_to_node[block_id] = changed_node

    def _remove_subtree(self, root: _RadixNode) -> None:
        stack = [root]
        while stack:
            node = stack.pop()
            for block_id in node.value:
                if self._block_to_node.get(block_id) is node:
                    del self._block_to_node[block_id]
            stack.extend(node.children.values())
            node.children.clear()
            node.parent = None

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool) -> None:
        if num_full_blocks <= 0:
            return
        block_hashes: list[int] = []
        block_ids: list[int] = []
        prev_hash = -1
        blocks = pool.blocks
        for i in range(num_full_blocks):
            block_id = seq.block_table[i]
            token_ids = seq.block_token_ids(i)
            prev_hash = compute_block_hash(token_ids, prev_hash)
            block_hashes.append(prev_hash)
            block_ids.append(block_id)
            # in this uncompleted version, publish is used only when a sequence finished
            blocks[block_id].reset(prev_hash, token_ids)

        pinned_node = self.tree.insert(block_hashes, block_ids)
        self._reindex_changed_nodes(pinned_node)

        # 同一个seq_id可能再次publish,换成新的pinned节点之前要把旧的交还
        prev_node = self._pinned_node_by_seq.pop(seq.seq_id, None)
        if prev_node is not None:
            self.tree.dec_ref(prev_node)
        self.tree.inc_ref(pinned_node)
        self._pinned_node_by_seq[seq.seq_id] = pinned_node

    def match(self, seq: Sequence, pool: BlockPool) -> list[int]:
        num_full = seq.num_full_blocks()
        if num_full <= 0:
            return []
        block_hashes = self._compute_block_hashes(seq, num_full)
        cached_block_ids, matched_node = self.tree.match_prefix(block_hashes)
        if matched_node is not self.tree.root:
            self._reindex_changed_nodes(matched_node)

        reusable_block_ids: list[int] = []
        blocks = pool.blocks
        for i, block_id in enumerate(cached_block_ids[:num_full]):
            if block_id < 0: # 无效/占位 id
                break
            block = blocks[block_id]
            content_ok = ( # 以防块已被复用重写或哈希碰撞
                    block.hash == block_hashes[i]
                    and block.token_ids == seq.block_token_ids(i)
            )
            still_in_pool = block_id in pool.used_ids or block_id in pool.cached_ids
            if not (content_ok and still_in_pool):
                break
            reusable_block_ids.append(block_id)
        return reusable_block_ids

    def pin_matched_prefix(self, seq: Sequence, num_blocks: int) -> None:
        if num_blocks <= 0:
            return
        block_hashes = self._compute_block_hashes(seq, num_blocks)
        _cached_block_ids, matched_node = self.tree.match_prefix(block_hashes)
        if matched_node is not self.tree.root:
            self._reindex_changed_nodes(matched_node)
        prev_node = self._pinned_node_by_seq.pop(seq.seq_id, None)
        if prev_node is not None:
            self.tree.dec_ref(prev_node)
        self.tree.inc_ref(matched_node)
        self._pinned_node_by_seq[seq.seq_id] = matched_node

    def invalidate(self, block_id: int, pool: BlockPool) -> None:
        node = self._block_to_node.pop(block_id, None)
        if node is None or block_id not in node.value:
            return
        split_index = node.value.index(block_id)

        for child in node.children.values():
            self._remove_subtree(child)
        node.children.clear()

        for stale_block_id in node.value[split_index:]:
            if self._block_to_node.get(stale_block_id) is node:
                del self._block_to_node[stale_block_id]

        if split_index == 0:
            parent = node.parent
            if parent is not None and node.key:
                if parent.children.get(node.key[0]) is node:
                    del parent.children[node.key[0]]
            node.parent = None
            node.key = ()
            node.value = ()
        else:
            node.key = node.key[:split_index]
            node.value = node.value[:split_index]

    def release_seq(self, seq_id: int) -> None:
        node = self._pinned_node_by_seq.pop(seq_id, None)
        if node is not None:
            self.tree.dec_ref(node)
