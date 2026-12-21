#pragma once

/*
 * 功能：根据 rank、AIV core 和端口模式计算 Combine lane、通道表偏移及 TileXR QP slot。
 * 调用关系：原生 Host 通道建表、Device Jetty 和 TileXR Combine 适配共同使用这些索引规则。
 */

#include <deep_gemm/common.hpp>

namespace deep_gemm::urma {

constexpr uint32_t kCombineNumLanes = 2;

// port_mode: 0 preserves the upstream selection; 6 and 8 force 6 or 6+2 ports.
__aicore__ constexpr uint32_t combine_num_lanes(uint32_t num_ranks, uint32_t port_mode = 0) {
    return port_mode == 8 or (port_mode == 0 and (num_ranks == 32 or num_ranks == 64)) ? kCombineNumLanes : 1;
}

// Lane 1 uses the 2-port endpoint; lane 0 uses the 6-port endpoint.
__aicore__ constexpr uint32_t combine_lane(uint32_t core, uint32_t rank, uint32_t num_ranks, uint32_t port_mode = 0) {
    return combine_num_lanes(num_ranks, port_mode) == kCombineNumLanes and core % 4 == rank % 4 ? 1 : 0;
}

// TileXR的6口QP在前、2口QP在后；保留原生每rank八个2口AIV的选择。
__aicore__ constexpr uint32_t tilexr_combine_qp_slot(uint32_t core, uint32_t rank,
                                                   uint32_t num_ranks, uint32_t port_mode) {
    if (combine_num_lanes(num_ranks, port_mode) == 1)
        return core;
    const auto selected = rank % 4, offset = core % 4, group = core / 4;
    return offset == selected ? 24 + group : group * 3 + offset - (offset > selected);
}

// Every lane retains the original [owner SQs][peer-rank channels] layout.
__aicore__ constexpr uint32_t combine_lane_table_offset(uint32_t lane, uint32_t num_owners, uint32_t num_ranks) {
    return lane * (num_owners + num_ranks);
}

} // namespace deep_gemm::urma
