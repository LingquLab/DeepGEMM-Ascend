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
    if (force_mte or low_latency is False or
            (ep, local_ranks, hidden, intermediate_hidden, experts, topk, shared)
            != (64, 8, 5120, 2304, 384, 6, 1)):
        return PodUnionFlashPolicy(False, None)
    if num_tokens == 256:
        return PodUnionFlashPolicy(True, None)
    if num_tokens in (512, 1024):
        return PodUnionFlashPolicy(True, 'v5')
    return PodUnionFlashPolicy(False, None)
