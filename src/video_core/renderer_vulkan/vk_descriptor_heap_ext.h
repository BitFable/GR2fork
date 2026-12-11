// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include <tsl/robin_map.h>

#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"

namespace Vulkan {

class HeapDescriptorSources;
class Instance;

/// Keeps an image view or a sampler registered as a source of heap descriptors until it dies.
class HeapDescriptorRegistration {
public:
    HeapDescriptorRegistration() noexcept = default;
    HeapDescriptorRegistration(HeapDescriptorSources& sources_, u64 handle_,
                               bool is_sampler_) noexcept
        : sources{&sources_}, handle{handle_}, is_sampler{is_sampler_} {}
    ~HeapDescriptorRegistration();

    HeapDescriptorRegistration(const HeapDescriptorRegistration&) = delete;
    HeapDescriptorRegistration& operator=(const HeapDescriptorRegistration&) = delete;

    HeapDescriptorRegistration(HeapDescriptorRegistration&& other) noexcept;
    HeapDescriptorRegistration& operator=(HeapDescriptorRegistration&& other) noexcept;

private:
    HeapDescriptorSources* sources{};
    u64 handle{};
    bool is_sampler{};
};

/// VK_EXT_descriptor_heap writes image and sampler descriptors from create infos instead of
/// handles. This keeps the create info of every registered image view and sampler, and the
/// descriptor bytes written from it, so a bind only copies bytes.
class HeapDescriptorSources {
public:
    explicit HeapDescriptorSources(const Instance& instance);
    ~HeapDescriptorSources();

    [[nodiscard]] HeapDescriptorRegistration RegisterImageView(
        vk::ImageView view, const vk::ImageViewCreateInfo& create_info);
    [[nodiscard]] HeapDescriptorRegistration RegisterSampler(
        vk::Sampler sampler, const vk::SamplerCreateInfo& create_info);

    /// Held while the pointers the readers below return are in use.
    [[nodiscard]] std::unique_lock<std::mutex> Lock() {
        return std::unique_lock{mutex};
    }

    /// The bytes of the view as a descriptor of the type, for an image in the layout.
    [[nodiscard]] const std::byte* ImageDescriptor(vk::ImageView view, vk::DescriptorType type,
                                                   vk::ImageLayout layout);

    [[nodiscard]] const std::byte* SamplerDescriptor(vk::Sampler sampler) const;

private:
    friend class HeapDescriptorRegistration;

    struct CachedImageDescriptor {
        vk::DescriptorType type;
        vk::ImageLayout layout;
        std::vector<std::byte> bytes;
    };

    struct ImageSource {
        vk::ImageViewCreateInfo create_info;
        vk::ImageViewUsageCreateInfo usage;
        vk::ImageViewMinLodCreateInfoEXT min_lod;
        std::vector<CachedImageDescriptor> descriptors;
    };

    struct SamplerSource {
        std::vector<std::byte> bytes;
        bool has_border_color_index{};
        u32 border_color_index{};
    };

    void Unregister(u64 handle, bool is_sampler);

    vk::Device device;
    u64 image_descriptor_size{};
    u64 sampler_descriptor_size{};
    std::mutex mutex;
    tsl::robin_map<u64, std::unique_ptr<ImageSource>> images;
    tsl::robin_map<u64, std::unique_ptr<SamplerSource>> samplers;
};

/// Placement of a set layout's descriptors inside the regions one set takes in the resource and
/// sampler heaps, the mappings that make the shader's set and binding decorations find them, and
/// the translation of descriptor writes into those regions.
class DescriptorHeapExtLayout {
public:
    /// Where in push data the byte offsets of the set's regions in each heap go.
    static constexpr u32 ResourceOffsetPushOffset = 128;
    static constexpr u32 SamplerOffsetPushOffset = 132;
    /// Bytes of push data a draw writes: the shader's push constants and both offsets.
    static constexpr u32 PushDataSize = SamplerOffsetPushOffset + sizeof(u32);

    void Build(const Instance& instance, std::span<const vk::DescriptorSetLayoutBinding> bindings);

    /// Bytes one set occupies in the resource heap.
    [[nodiscard]] u64 ResourceSize() const noexcept {
        return resource_size;
    }

    /// Bytes one set occupies in the sampler heap.
    [[nodiscard]] u64 SamplerSize() const noexcept {
        return sampler_size;
    }

    [[nodiscard]] vk::ShaderDescriptorSetAndBindingMappingInfoEXT MappingInfo() const noexcept {
        return {
            .mappingCount = static_cast<u32>(mappings.size()),
            .pMappings = mappings.data(),
        };
    }

    /// Stores every descriptor the writes describe at its place in the set's regions. The writes
    /// follow the vkUpdateDescriptorSets rules, including the spill of a write into the bindings
    /// that follow its first one.
    void Write(std::span<const vk::WriteDescriptorSet> writes, std::byte* resource_set,
               std::byte* sampler_set) const;

private:
    struct Slot {
        u32 offset;
        u32 count;
    };

    vk::Device device;
    HeapDescriptorSources* sources{};
    // Indexed by binding number; numbers no binding uses have a zero count.
    std::vector<Slot> slots;
    std::vector<vk::DescriptorSetAndBindingMappingEXT> mappings;
    u64 resource_size{};
    u64 sampler_size{};
    u32 buffer_descriptor_size{};
    u32 image_descriptor_size{};
    u32 sampler_descriptor_size{};
};

/// Mapped buffers holding a sampler heap and a resource heap each, written with the descriptors
/// of a draw. A chunk is bound as both heaps of a command buffer and holds many sets; one is
/// retired once the GPU passes the last tick that used it.
class DescriptorHeapExtPool final : public ResourcePool {
public:
    explicit DescriptorHeapExtPool(const Instance& instance, Semaphore* work_semaphore);
    ~DescriptorHeapExtPool() override;

    void Allocate(std::size_t begin, std::size_t end) override;

    struct Reservation {
        std::byte* resource;
        std::byte* sampler;
        u32 resource_offset;
        u32 sampler_offset;
        vk::BindHeapInfoEXT resource_heap;
        vk::BindHeapInfoEXT sampler_heap;
    };

    /// Reserves the regions of one set for the tick being recorded. resource and sampler are
    /// write-only; the offsets are where the regions start in their heaps.
    [[nodiscard]] Reservation Reserve(u64 resource_bytes, u64 sampler_bytes);

    /// Makes the host writes to a reservation visible to the device.
    void Flush(const Reservation& reservation, u64 resource_bytes, u64 sampler_bytes);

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

    struct HeapGeometry {
        u64 offset{};
        u64 size{};
        u64 usable{};
        u64 reserved{};
        u64 alignment{};
    };

    const Instance& instance;
    std::vector<Chunk> chunks;
    HeapGeometry sampler_heap;
    HeapGeometry resource_heap;
    u64 chunk_bytes{};
    std::size_t current{};
    u64 sampler_cursor{};
    u64 resource_cursor{};
    bool has_current{};
    u64 reservations_{};
    u64 bytes_{};
};

} // namespace Vulkan
