#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
/*
 * 功能：定义 Host 桥接与 Device Combine 共同读取的 TileXR 通道描述布局。
 * 调用关系：Host 填入 UDMAInfo、remote base 和 QP 起点，Device 适配据此访问 SDK 队列。
 * 资源与生命周期：描述仅保存地址和索引，不持有 communicator、队列或注册内存。
 */
#include <cstdint>
namespace deep_gemm::tilexr {
struct TileXRChannel {
    uint64_t info;
    uint64_t remote_base;
    uint64_t bytes;
    uint32_t peer;
    uint32_t qp;
};
static_assert(sizeof(TileXRChannel) == 32);
}
