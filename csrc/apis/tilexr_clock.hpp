#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
/*
 * 功能：校验 TileXR buffer 内的 mailbox 区间，并为 clock 创建对应的 peer view。
 * 调用关系：由 apis/mega_moe.hpp 在 SymmBuffer 定义后、同一 namespace 内包含并注册。
 * 资源与生命周期：返回的 view 借用 buffer；pybind keep_alive 保留传入的 SymmBuffer，
 * 外部 communicator 仍由调用方持有。
 */

static void register_tilexr_clock(py::module_& m) {
    m.def("_tilexr_clock_mailboxes", [](const SymmBuffer& owner, uint64_t offset, uint64_t bytes) {
        const auto world = owner.buffer_ptrs.size();
        TORCH_CHECK(owner.allocation == nullptr,
                    "clock mailbox borrowing requires a TileXR-owned buffer");
        TORCH_CHECK(tilexr_world_is_power_of_two(world) && world <= layout::kNumMaxRanks,
                    "clock mailboxes require power-of-two ranks within the peer table capacity");
        TORCH_CHECK(offset % alignof(clock_align::Mailbox) == 0 &&
                    bytes == world * sizeof(clock_align::Mailbox) &&
                    offset <= owner.buffer.nbytes() && bytes <= owner.buffer.nbytes() - offset,
                    "clock mailboxes must occupy an aligned, dedicated region inside the TileXR buffer");
        const auto local = reinterpret_cast<int64_t>(owner.buffer.data_ptr());
        const auto found = std::find(owner.buffer_ptrs.begin(), owner.buffer_ptrs.end(), local);
        TORCH_CHECK(found != owner.buffer_ptrs.end(), "TileXR local buffer is missing from peer mappings");
        const auto rank = static_cast<uint32_t>(found - owner.buffer_ptrs.begin());
        std::vector<int64_t> peers;
        peers.reserve(world);
        for (const auto pointer : owner.buffer_ptrs) {
            TORCH_CHECK(pointer > 0 && offset <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - pointer),
                        "invalid TileXR mailbox peer mapping");
            peers.push_back(pointer + static_cast<int64_t>(offset));
        }
        const c10::DeviceGuard guard(owner.buffer.device());
        return std::make_unique<SymmBuffer>(rank, peers, static_cast<int64_t>(bytes),
            owner.tilexr_include, 0);
    }, py::arg("owner"), py::arg("offset"), py::arg("bytes"), py::keep_alive<0, 1>());
}
