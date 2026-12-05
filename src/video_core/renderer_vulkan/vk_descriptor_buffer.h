// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <span>
#include <vector>

#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"

namespace Vulkan {

class Instance;

/// Placement of a set layout's descriptors inside the memory of one VK_EXT_descriptor_buffer set,
/// and the translation of descriptor writes into that memory.
class DescriptorBufferLayout {
public:
    void Build(const Instance& instance, vk::DescriptorSetLayout set_layout,
               std::span<const vk::DescriptorSetLayoutBinding> bindings);

    /// Bytes one set of the layout occupies.
    [[nodiscard]] u64 Size() const noexcept {
        return size;
    }

    /// Stores every descriptor the writes describe at its place in set_memory. The writes follow
    /// the vkUpdateDescriptorSets rules, including the spill of a write into the bindings that
    /// follow its first one.
    void Write(std::span<const vk::WriteDescriptorSet> writes, std::byte* set_memory) const;

private:
    struct Slot {
        u32 offset;
        u32 count;
    };

    vk::Device device;
    // Indexed by binding number; numbers no binding uses have a zero count.
    std::vector<Slot> slots;
    u64 size{};
    u32 storage_buffer_size{};
    u32 sampled_image_size{};
    u32 storage_image_size{};
    u32 sampler_size{};
};

/// Mapped buffers the descriptors of a draw are written into. Each one is bound as the single
/// descriptor buffer of a command buffer and holds many sets; one is retired once the GPU passes
/// the last tick that used it.
class DescriptorBufferPool final : public ResourcePool {
public:
    explicit DescriptorBufferPool(const Instance& instance, Semaphore* work_semaphore);
    ~DescriptorBufferPool() override;

    void Allocate(std::size_t begin, std::size_t end) override;

    struct Reservation {
        std::byte* data;
        u64 offset;
        vk::DeviceAddress address;
    };

    /// Reserves size bytes for the tick being recorded. data is write-only; address is the
    /// buffer to bind and offset where the reservation starts in it.
    [[nodiscard]] Reservation Reserve(u64 size);

    /// Makes the host writes to a reservation visible to the device.
    void Flush(const Reservation& reservation, u64 size);

    struct Stats {
        u64 reservations;
        u64 bytes;
        u64 chunks;
    };
    /// GPU command thread: returns and resets the census; chunks is a gauge.
    Stats DrainStats();

private:
    struct Chunk {
        VideoCore::UniqueBuffer buffer;
        std::byte* mapped{};
        bool coherent{};
    };

    const Instance& instance;
    std::vector<Chunk> chunks;
    u64 chunk_size{};
    u64 alignment{};
    std::size_t current{};
    u64 cursor{};
    bool has_current{};
    u64 reservations_{};
    u64 bytes_{};
};

} // namespace Vulkan
