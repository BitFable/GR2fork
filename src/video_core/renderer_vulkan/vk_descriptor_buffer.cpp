// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>

#include "common/alignment.h"
#include "common/assert.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"

#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

constexpr u64 TargetChunkSize = 4_MB;
constexpr std::size_t ChunkGrowStep = 2;
constexpr u64 MinReservationAlignment = 64;

} // namespace

void DescriptorBufferLayout::Build(const Instance& instance, vk::DescriptorSetLayout set_layout,
                                   std::span<const vk::DescriptorSetLayoutBinding> bindings) {
    device = instance.GetDevice();
    const auto& props = instance.GetDescriptorBufferProperties();
    // Robust buffer access is always on, which selects the robust descriptor size.
    storage_buffer_size = static_cast<u32>(props.robustStorageBufferDescriptorSize);
    sampled_image_size = static_cast<u32>(props.sampledImageDescriptorSize);
    storage_image_size = static_cast<u32>(props.storageImageDescriptorSize);
    sampler_size = static_cast<u32>(props.samplerDescriptorSize);
    size = Common::AlignUp(device.getDescriptorSetLayoutSizeEXT(set_layout),
                           props.descriptorBufferOffsetAlignment);

    u32 binding_count = 0;
    for (const auto& binding : bindings) {
        binding_count = std::max(binding_count, binding.binding + 1);
    }
    slots.assign(binding_count, Slot{});
    for (const auto& binding : bindings) {
        slots[binding.binding] = Slot{
            .offset = static_cast<u32>(
                device.getDescriptorSetLayoutBindingOffsetEXT(set_layout, binding.binding)),
            .count = binding.descriptorCount,
        };
    }
}

void DescriptorBufferLayout::Write(std::span<const vk::WriteDescriptorSet> writes,
                                   std::byte* set_memory) const {
    for (const auto& write : writes) {
        u32 binding = write.dstBinding;
        u32 element = write.dstArrayElement;
        u32 stride = 0;
        switch (write.descriptorType) {
        case vk::DescriptorType::eStorageBuffer:
            stride = storage_buffer_size;
            break;
        case vk::DescriptorType::eSampledImage:
            stride = sampled_image_size;
            break;
        case vk::DescriptorType::eStorageImage:
            stride = storage_image_size;
            break;
        case vk::DescriptorType::eSampler:
            stride = sampler_size;
            break;
        default:
            UNREACHABLE_MSG("Unexpected descriptor type {}", vk::to_string(write.descriptorType));
        }
        for (u32 i = 0; i < write.descriptorCount; ++i, ++element) {
            ASSERT_MSG(binding < slots.size(), "Descriptor write is outside of its layout");
            while (element >= slots[binding].count) {
                element -= slots[binding].count;
                ++binding;
                ASSERT_MSG(binding < slots.size(), "Descriptor write is outside of its layout");
            }
            std::byte* const dst = set_memory + slots[binding].offset + u64{element} * stride;
            vk::DescriptorGetInfoEXT get_info{};
            switch (write.descriptorType) {
            case vk::DescriptorType::eStorageBuffer: {
                const vk::DescriptorBufferInfo& info = write.pBufferInfo[i];
                vk::DescriptorAddressInfoEXT address_info{};
                get_info.type = vk::DescriptorType::eStorageBuffer;
                // A null buffer asks for a null descriptor, which a null pointer produces.
                if (info.buffer) {
                    ASSERT_MSG(info.range != VK_WHOLE_SIZE,
                               "A descriptor buffer cannot take a whole-size range");
                    address_info.address =
                        device.getBufferAddress({.buffer = info.buffer}) + info.offset;
                    address_info.range = info.range;
                    get_info.data.pStorageBuffer = &address_info;
                }
                device.getDescriptorEXT(get_info, stride, dst);
                break;
            }
            case vk::DescriptorType::eSampledImage:
                get_info.type = vk::DescriptorType::eSampledImage;
                get_info.data.pSampledImage = &write.pImageInfo[i];
                device.getDescriptorEXT(get_info, stride, dst);
                break;
            case vk::DescriptorType::eStorageImage:
                get_info.type = vk::DescriptorType::eStorageImage;
                get_info.data.pStorageImage = &write.pImageInfo[i];
                device.getDescriptorEXT(get_info, stride, dst);
                break;
            default:
                get_info.type = vk::DescriptorType::eSampler;
                get_info.data.pSampler = &write.pImageInfo[i].sampler;
                device.getDescriptorEXT(get_info, stride, dst);
                break;
            }
        }
    }
}

DescriptorBufferPool::DescriptorBufferPool(const Instance& instance_, Semaphore* work_semaphore_)
    : ResourcePool{work_semaphore_, ChunkGrowStep}, instance{instance_} {
    const auto& props = instance.GetDescriptorBufferProperties();
    alignment = std::max<u64>(props.descriptorBufferOffsetAlignment, MinReservationAlignment);
    chunk_size =
        Common::AlignDown(std::min({TargetChunkSize, u64{props.maxResourceDescriptorBufferRange},
                                    u64{props.maxSamplerDescriptorBufferRange}}),
                          alignment);
    ASSERT_MSG(chunk_size != 0, "Descriptor buffer range limits leave no room for a chunk");
}

DescriptorBufferPool::~DescriptorBufferPool() {
    // The newest tick bounds every chunk still in flight.
    const u64 newest = ticks.empty() ? 0 : *std::ranges::max_element(ticks);
    if (newest != 0) {
        work_semaphore->Wait(newest);
    }
}

void DescriptorBufferPool::Allocate(std::size_t begin, std::size_t end) {
    chunks.reserve(end);
    for (std::size_t i = begin; i < end; ++i) {
        Chunk& chunk = chunks.emplace_back(
            Chunk{VideoCore::UniqueBuffer{instance.GetDevice(), instance.GetAllocator()}});
        vk::BufferCreateInfo buffer_ci = {
            .size = chunk_size,
            .usage = vk::BufferUsageFlagBits::eResourceDescriptorBufferEXT |
                     vk::BufferUsageFlagBits::eSamplerDescriptorBufferEXT |
                     vk::BufferUsageFlagBits::eShaderDeviceAddress,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        VmaAllocationInfo alloc_info{};
        chunk.buffer.Create(buffer_ci, VideoCore::MemoryType::Stream, &alloc_info);
        ASSERT_MSG(alloc_info.pMappedData != nullptr, "Descriptor buffer chunk is not mapped");
        chunk.mapped = static_cast<std::byte*>(alloc_info.pMappedData);
        VkMemoryPropertyFlags property_flags{};
        vmaGetAllocationMemoryProperties(instance.GetAllocator(), chunk.buffer.allocation,
                                         &property_flags);
        chunk.coherent = property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        SetObjectName(instance.GetDevice(), chunk.buffer.buffer, "DescriptorBufferPool: Chunk {}",
                      i);
    }
}

DescriptorBufferPool::Reservation DescriptorBufferPool::Reserve(u64 size) {
    size = Common::AlignUp(size, alignment);
    ASSERT_MSG(size <= chunk_size, "A descriptor set of {} bytes does not fit a {} byte chunk",
               size, chunk_size);
    if (!has_current || cursor + size > chunk_size) {
        current = CommitResource();
        cursor = 0;
        has_current = true;
    }
    // A chunk is shared by every batch recorded while it is current.
    ticks[current] = work_semaphore->CurrentTick();
    const Chunk& chunk = chunks[current];
    const Reservation reservation{
        .data = chunk.mapped + cursor,
        .offset = cursor,
        .address = chunk.buffer.bda_addr,
    };
    cursor += size;
    ++reservations_;
    bytes_ += size;
    return reservation;
}

void DescriptorBufferPool::Flush(const Reservation& reservation, u64 size) {
    const Chunk& chunk = chunks[current];
    if (chunk.coherent) {
        return;
    }
    vmaFlushAllocation(instance.GetAllocator(), chunk.buffer.allocation, reservation.offset, size);
}

DescriptorBufferPool::Stats DescriptorBufferPool::DrainStats() {
    const Stats out{reservations_, bytes_, chunks.size()};
    reservations_ = bytes_ = 0;
    return out;
}

} // namespace Vulkan
