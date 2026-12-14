from __future__ import annotations

from typing import TYPE_CHECKING

from .hash_utils import compute_block_hash

if TYPE_CHECKING: # 用于类型检查，避免运行时循环导入
    from ..pool import BlockPool
    from ..sequence import Sequence

class HashPrefixIndexer:
    def __init__(self) -> None:
        self._hash_to_block_id: dict[int, int] = {}

    def publish(self, seq: Sequence, num_full_blocks: int, pool: BlockPool) -> None:
        if num_full_blocks <= 0:
            return
        h = -1
        for i in range(num_full_blocks):
            bid = seq.block_table[i]
            tokens = seq.block_token_ids(i) # token_ids of the i-th block
            h = compute_block_hash(tokens, h)
            pool.blocks[bid].reset(h, tokens)
            existing_bid = self._hash_to_block_id.get(h, -1)
            if existing_bid < 0 or pool.blocks[existing_bid].token_ids == tokens: # in case of hash collision
                self._hash_to_block_id[h] = bid

    def match(self, seq: Sequence, pool) -> list[int]:
        h = -1
        hit: list[int] = []
        for i in range(seq.num_full_blocks()):
            tokens = seq.block_token_ids(i)
            h = compute_block_hash(tokens, h)
            bid = self._hash_to_block_id[h]
            if bid < 0:
                break
            block = pool.blocks[bid]
            if block.token_ids != tokens: # in case of hash collision
                break
            if bid not in pool.used_ids and bid not in pool.cached_ids: # equals in free_ids but in a safety way, and also for the reserved reserved_ids, evicting_ids, etc
                break
            hit.append(bid)
        return hit

    def invalidate(self, block_ids: int, pool: BlockPool) -> None: # 页要作废时，立刻把指向它的索引条目删掉，防止后续请求命中一块已经被回收或即将被重写的块。
        block = pool.blocks[block_ids]
        if block.hash != -1 and self._hash_to_block_id.get(block.hash) == block_ids: # in case of hash collision
            del self._hash_to_block_id[block.hash]

    def release_seq(self, seq_id: int) -> None:
        return

