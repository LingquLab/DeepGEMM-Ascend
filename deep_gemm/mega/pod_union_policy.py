"""功能：按 rank 规模、token 数、low_latency 和显式开关选择 MTE 或 URMA V0 Combine。
调用关系：原生测试和 TileXR 参数校验共用此策略；返回 backend 选择，不创建通信资源。
"""

from typing import Literal, NamedTuple


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: Literal['v5'] | None

    @property
    def backend(self) -> str:
        return (self.union_sync or 'v0') if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int, *, ep: int, local_ranks: int,
                                  hidden: int, intermediate_hidden: int, experts: int,
                                  topk: int, shared: int, low_latency: bool | None,
                                  force_mte: bool = False, force_urma_v0: bool = False) -> PodUnionFlashPolicy:
    if force_urma_v0:
        if force_mte or low_latency is False or ep not in (8, 16, 32, 64) or not 0 <= num_tokens <= 4096:
            raise ValueError('urma-v0 要求 EP8/16/32/64、LL=1（或auto）且每rank token数不超过4096')
        return PodUnionFlashPolicy(True, None)
    # 与上游保持一致：所有支持的 LL 规模统一使用 URMA V0。
    enabled = (not force_mte and low_latency is not False and
               ep in (8, 16, 32, 64) and 0 <= num_tokens <= 4096)
    return PodUnionFlashPolicy(enabled, None)
