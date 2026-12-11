// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_vulkan/vk_descriptor_heap_ext.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"

#include <vk_mem_alloc.h>

namespace Vulkan {

namespace {

constexpr u64 TargetResourceHeapSize = 4_MB;
constexpr u64 TargetSamplerHeapSize = 1_MB;
constexpr std::size_t ChunkGrowStep = 2;

template <typename Handle>
u64 HandleKey(Handle handle) {
    return std::bit_cast<u64>(static_cast<typename Handle::CType>(handle));
}

} // namespace

HeapDescriptorRegistration::~HeapDescriptorRegistration() {
    if (sources) {
        sources->Unregister(handle, is_sampler);
    }
}

HeapDescriptorRegistration::HeapDescriptorRegistration(HeapDescriptorRegistration&& other) noexcept
    : sources{std::exchange(other.sources, nullptr)}, handle{other.handle},
      is_sampler{other.is_sampler} {}

HeapDescriptorRegistration& HeapDescriptorRegistration::operator=(
    HeapDescriptorRegistration&& other) noexcept {
    if (this != &other) {
        if (sources) {
            sources->Unregister(handle, is_sampler);
        }
        sources = std::exchange(other.sources, nullptr);
        handle = other.handle;
        is_sampler = other.is_sampler;
    }
    return *this;
}

HeapDescriptorSources::HeapDescriptorSources(const Instance& instance)
    : device{instance.GetDevice()},
      image_descriptor_size{instance.GetDescriptorHeapProperties().imageDescriptorSize},
      sampler_descriptor_size{instance.GetDescriptorHeapProperties().samplerDescriptorSize} {}

HeapDescriptorSources::~HeapDescriptorSources() {
    for (const auto& [handle, source] : samplers) {
        if (source->has_border_color_index) {
            device.unregisterCustomBorderColorEXT(source->border_color_index);
        }
    }
}

HeapDescriptorRegistration HeapDescriptorSources::RegisterImageView(
    vk::ImageView view, const vk::ImageViewCreateInfo& create_info) {
    auto source = std::make_unique<ImageSource>();
    source->create_info = create_info;
    bool has_usage = false;
    bool has_min_lod = false;
    for (const auto* base = static_cast<const vk::BaseInStructure*>(create_info.pNext); base;
         base = base->pNext) {
        switch (base->sType) {
        case vk::StructureType::eImageViewUsageCreateInfo:
            source->usage = *reinterpret_cast<const vk::ImageViewUsageCreateInfo*>(base);
            has_usage = true;
            break;
        case vk::StructureType::eImageViewMinLodCreateInfoEXT:
            source->min_lod = *reinterpret_cast<const vk::ImageViewMinLodCreateInfoEXT*>(base);
            has_min_lod = true;
            break;
        default:
            UNREACHABLE_MSG("Unexpected image view create info structure {}",
                            vk::to_string(base->sType));
        }
    }
    source->min_lod.pNext = nullptr;
    source->usage.pNext = has_min_lod ? &source->min_lod : nullptr;
    source->create_info.pNext = nullptr;
    if (has_usage) {
        source->create_info.pNext = &source->usage;
    } else if (has_min_lod) {
        source->create_info.pNext = &source->min_lod;
    }

    const u64 key = HandleKey(view);
    std::scoped_lock lock{mutex};
    const bool inserted = images.try_emplace(key, std::move(source)).second;
    ASSERT_MSG(inserted, "Image view is registered as a heap descriptor source twice");
    return HeapDescriptorRegistration{*this, key, false};
}

HeapDescriptorRegistration HeapDescriptorSources::RegisterSampler(
    vk::Sampler sampler, const vk::SamplerCreateInfo& create_info) {
    auto source = std::make_unique<SamplerSource>();
    vk::SamplerCreateInfo sampler_ci = create_info;
    sampler_ci.pNext = nullptr;
    vk::SamplerCustomBorderColorCreateInfoEXT border_color{};
    vk::SamplerCustomBorderColorIndexCreateInfoEXT border_color_index{};
    bool has_border_color = false;
    for (const auto* base = static_cast<const vk::BaseInStructure*>(create_info.pNext); base;
         base = base->pNext) {
        switch (base->sType) {
        case vk::StructureType::eSamplerCustomBorderColorCreateInfoEXT:
            border_color =
                *reinterpret_cast<const vk::SamplerCustomBorderColorCreateInfoEXT*>(base);
            border_color.pNext = nullptr;
            has_border_color = true;
            break;
        default:
            UNREACHABLE_MSG("Unexpected sampler create info structure {}",
                            vk::to_string(base->sType));
        }
    }
    if (has_border_color) {
        u32 index{};
        const vk::Result result = device.registerCustomBorderColorEXT(&border_color, false, &index);
        if (result == vk::Result::eSuccess) {
            source->has_border_color_index = true;
            source->border_color_index = index;
            border_color_index.index = index;
            border_color.pNext = &border_color_index;
            sampler_ci.pNext = &border_color;
        } else {
            LOG_WARNING(Render_Vulkan,
                        "Custom border color registration failed ({}), falling back to black",
                        vk::to_string(result));
            sampler_ci.borderColor = vk::BorderColor::eFloatOpaqueBlack;
        }
    }

    source->bytes.resize(sampler_descriptor_size);
    const vk::HostAddressRangeEXT range{
        .address = source->bytes.data(),
        .size = source->bytes.size(),
    };
    const vk::Result result = device.writeSamplerDescriptorsEXT(1, &sampler_ci, &range);
    ASSERT_MSG(result == vk::Result::eSuccess, "Failed to write a sampler descriptor: {}",
               vk::to_string(result));

    const u64 key = HandleKey(sampler);
    std::scoped_lock lock{mutex};
    const bool inserted = samplers.try_emplace(key, std::move(source)).second;
    ASSERT_MSG(inserted, "Sampler is registered as a heap descriptor source twice");
    return HeapDescriptorRegistration{*this, key, true};
}

void HeapDescriptorSources::Unregister(u64 handle, bool is_sampler) {
    std::scoped_lock lock{mutex};
    if (!is_sampler) {
        images.erase(handle);
        return;
    }
    const auto it = samplers.find(handle);
    if (it == samplers.end()) {
        return;
    }
    if (it->second->has_border_color_index) {
        device.unregisterCustomBorderColorEXT(it->second->border_color_index);
    }
    samplers.erase(it);
}

const std::byte* HeapDescriptorSources::ImageDescriptor(vk::ImageView view, vk::DescriptorType type,
                                                        vk::ImageLayout layout) {
    const auto it = images.find(HandleKey(view));
    ASSERT_MSG(it != images.end(), "Image view is not a registered heap descriptor source");
    ImageSource& source = *it->second;
    for (const auto& cached : source.descriptors) {
        if (cached.type == type && cached.layout == layout) {
            return cached.bytes.data();
        }
    }

    const vk::ImageDescriptorInfoEXT image_info{
        .pView = &source.create_info,
        .layout = layout,
    };
    vk::ResourceDescriptorInfoEXT info{.type = type};
    info.data.pImage = &image_info;
    std::vector<std::byte> bytes(image_descriptor_size);
    const vk::HostAddressRangeEXT range{
        .address = bytes.data(),
        .size = bytes.size(),
    };
    const vk::Result result = device.writeResourceDescriptorsEXT(1, &info, &range);
    ASSERT_MSG(result == vk::Result::eSuccess, "Failed to write an image descriptor: {}",
               vk::to_string(result));
    return source.descriptors.emplace_back(CachedImageDescriptor{type, layout, std::move(bytes)})
        .bytes.data();
}

const std::byte* HeapDescriptorSources::SamplerDescriptor(vk::Sampler sampler) const {
    const auto it = samplers.find(HandleKey(sampler));
    ASSERT_MSG(it != samplers.end(), "Sampler is not a registered heap descriptor source");
    return it->second->bytes.data();
}

void DescriptorHeapExtLayout::Build(const Instance& instance,
                                    std::span<const vk::DescriptorSetLayoutBinding> bindings) {
    device = instance.GetDevice();
    sources = instance.GetHeapDescriptorSources();
    const auto& props = instance.GetDescriptorHeapProperties();
    buffer_descriptor_size = static_cast<u32>(props.bufferDescriptorSize);
    image_descriptor_size = static_cast<u32>(props.imageDescriptorSize);
    sampler_descriptor_size = static_cast<u32>(props.samplerDescriptorSize);

    u32 binding_count = 0;
    for (const auto& binding : bindings) {
        binding_count = std::max(binding_count, binding.binding + 1);
    }
    slots.assign(binding_count, Slot{});
    mappings.clear();
    mappings.reserve(bindings.size());

    u64 resource_cursor = 0;
    u64 sampler_cursor = 0;
    for (const auto& binding : bindings) {
        u32 stride = 0;
        u64* cursor = &resource_cursor;
        switch (binding.descriptorType) {
        case vk::DescriptorType::eStorageBuffer:
            stride = buffer_descriptor_size;
            break;
        case vk::DescriptorType::eSampledImage:
        case vk::DescriptorType::eStorageImage:
            stride = image_descriptor_size;
            break;
        case vk::DescriptorType::eSampler:
            stride = sampler_descriptor_size;
            cursor = &sampler_cursor;
            break;
        default:
            UNREACHABLE_MSG("Unexpected descriptor type {}", vk::to_string(binding.descriptorType));
        }
        *cursor = Common::AlignUp(*cursor, stride);
        slots[binding.binding] = Slot{
            .offset = static_cast<u32>(*cursor),
            .count = binding.descriptorCount,
        };
        vk::DescriptorSetAndBindingMappingEXT mapping{
            .descriptorSet = 0,
            .firstBinding = binding.binding,
            .bindingCount = 1,
            .resourceMask = vk::SpirvResourceTypeFlagBitsEXT::eAll,
            .source = vk::DescriptorMappingSourceEXT::eHeapWithPushIndex,
        };
        mapping.sourceData.pushIndex = vk::DescriptorMappingSourcePushIndexEXT{
            .heapOffset = slots[binding.binding].offset,
            .pushOffset = binding.descriptorType == vk::DescriptorType::eSampler
                              ? SamplerOffsetPushOffset
                              : ResourceOffsetPushOffset,
            .heapIndexStride = 1,
            .heapArrayStride = stride,
        };
        mappings.push_back(mapping);
        *cursor += u64{stride} * binding.descriptorCount;
    }
    resource_size =
        Common::AlignUp(resource_cursor, std::max(buffer_descriptor_size, image_descriptor_size));
    sampler_size = Common::AlignUp(sampler_cursor, sampler_descriptor_size);
}

void DescriptorHeapExtLayout::Write(std::span<const vk::WriteDescriptorSet> writes,
                                    std::byte* resource_set, std::byte* sampler_set) const {
    struct PendingDescriptor {
        vk::DescriptorType type;
        vk::DeviceAddressRangeEXT range;
        bool is_null;
        std::byte* dst;
        u32 size;
    };
    boost::container::small_vector<PendingDescriptor, 64> pending;

    {
        const auto lock = sources->Lock();
        for (const auto& write : writes) {
            u32 binding = write.dstBinding;
            u32 element = write.dstArrayElement;
            u32 stride = 0;
            std::byte* set_memory = resource_set;
            switch (write.descriptorType) {
            case vk::DescriptorType::eStorageBuffer:
                stride = buffer_descriptor_size;
                break;
            case vk::DescriptorType::eSampledImage:
            case vk::DescriptorType::eStorageImage:
                stride = image_descriptor_size;
                break;
            case vk::DescriptorType::eSampler:
                stride = sampler_descriptor_size;
                set_memory = sampler_set;
                break;
            default:
                UNREACHABLE_MSG("Unexpected descriptor type {}",
                                vk::to_string(write.descriptorType));
            }
            for (u32 i = 0; i < write.descriptorCount; ++i, ++element) {
                ASSERT_MSG(binding < slots.size(), "Descriptor write is outside of its layout");
                while (element >= slots[binding].count) {
                    element -= slots[binding].count;
                    ++binding;
                    ASSERT_MSG(binding < slots.size(), "Descriptor write is outside of its layout");
                }
                std::byte* const dst = set_memory + slots[binding].offset + u64{element} * stride;
                switch (write.descriptorType) {
                case vk::DescriptorType::eStorageBuffer: {
                    const vk::DescriptorBufferInfo& info = write.pBufferInfo[i];
                    PendingDescriptor descriptor{
                        .type = write.descriptorType,
                        .is_null = !info.buffer,
                        .dst = dst,
                        .size = stride,
                    };
                    if (info.buffer) {
                        ASSERT_MSG(info.range != VK_WHOLE_SIZE,
                                   "A descriptor heap cannot take a whole-size range");
                        descriptor.range = {
                            .address =
                                device.getBufferAddress({.buffer = info.buffer}) + info.offset,
                            .size = info.range,
                        };
                    }
                    pending.push_back(descriptor);
                    break;
                }
                case vk::DescriptorType::eSampledImage:
                case vk::DescriptorType::eStorageImage: {
                    const vk::DescriptorImageInfo& info = write.pImageInfo[i];
                    if (info.imageView) {
                        std::memcpy(dst,
                                    sources->ImageDescriptor(info.imageView, write.descriptorType,
                                                             info.imageLayout),
                                    stride);
                    } else {
                        pending.push_back({
                            .type = write.descriptorType,
                            .is_null = true,
                            .dst = dst,
                            .size = stride,
                        });
                    }
                    break;
                }
                default:
                    std::memcpy(dst, sources->SamplerDescriptor(write.pImageInfo[i].sampler),
                                stride);
                    break;
                }
            }
        }
    }

    if (pending.empty()) {
        return;
    }
    boost::container::small_vector<vk::ResourceDescriptorInfoEXT, 64> infos;
    boost::container::small_vector<vk::HostAddressRangeEXT, 64> ranges;
    infos.reserve(pending.size());
    ranges.reserve(pending.size());
    for (const auto& descriptor : pending) {
        vk::ResourceDescriptorInfoEXT& info =
            infos.emplace_back(vk::ResourceDescriptorInfoEXT{.type = descriptor.type});
        // A null pointer in the data asks for a null descriptor.
        info.data.pAddressRange = descriptor.is_null ? nullptr : &descriptor.range;
        ranges.push_back({.address = descriptor.dst, .size = descriptor.size});
    }
    const vk::Result result = device.writeResourceDescriptorsEXT(static_cast<u32>(infos.size()),
                                                                 infos.data(), ranges.data());
    ASSERT_MSG(result == vk::Result::eSuccess, "Failed to write resource descriptors: {}",
               vk::to_string(result));
}

DescriptorHeapExtPool::DescriptorHeapExtPool(const Instance& instance_, Semaphore* work_semaphore_)
    : ResourcePool{work_semaphore_, ChunkGrowStep}, instance{instance_} {
    const auto& props = instance.GetDescriptorHeapProperties();
    const auto make_heap = [](u64 target, u64 max_size, u64 min_reserved, u64 alignment) {
        HeapGeometry heap{};
        heap.alignment = alignment;
        heap.reserved = Common::AlignUp(min_reserved, alignment);
        ASSERT_MSG(max_size > heap.reserved, "Descriptor heap limits leave no room for a chunk");
        heap.usable = Common::AlignDown(std::min(target, max_size - heap.reserved), alignment);
        ASSERT_MSG(heap.usable != 0, "Descriptor heap limits leave no room for a chunk");
        heap.size = heap.usable + heap.reserved;
        return heap;
    };
    sampler_heap = make_heap(TargetSamplerHeapSize, props.maxSamplerHeapSize,
                             props.minSamplerHeapReservedRange, props.samplerDescriptorSize);
    resource_heap = make_heap(TargetResourceHeapSize, props.maxResourceHeapSize,
                              props.minResourceHeapReservedRange,
                              std::max(props.bufferDescriptorSize, props.imageDescriptorSize));
    sampler_heap.offset = 0;
    resource_heap.offset = Common::AlignUp(sampler_heap.size, props.resourceHeapAlignment);
    chunk_bytes = resource_heap.offset + resource_heap.size;
}

DescriptorHeapExtPool::~DescriptorHeapExtPool() {
    // The newest tick bounds every chunk still in flight.
    const u64 newest = ticks.empty() ? 0 : *std::ranges::max_element(ticks);
    if (newest != 0) {
        work_semaphore->Wait(newest);
    }
}

void DescriptorHeapExtPool::Allocate(std::size_t begin, std::size_t end) {
    const auto& props = instance.GetDescriptorHeapProperties();
    const u64 base_alignment = std::max(props.samplerHeapAlignment, props.resourceHeapAlignment);
    chunks.reserve(end);
    for (std::size_t i = begin; i < end; ++i) {
        Chunk& chunk = chunks.emplace_back(
            Chunk{VideoCore::UniqueBuffer{instance.GetDevice(), instance.GetAllocator()}});
        vk::BufferCreateInfo buffer_ci = {
            .size = chunk_bytes,
            .usage = vk::BufferUsageFlagBits::eDescriptorHeapEXT |
                     vk::BufferUsageFlagBits::eShaderDeviceAddress,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        VmaAllocationInfo alloc_info{};
        chunk.buffer.Create(buffer_ci, VideoCore::MemoryType::Stream, &alloc_info);
        ASSERT_MSG(alloc_info.pMappedData != nullptr, "Descriptor heap chunk is not mapped");
        ASSERT_MSG(chunk.buffer.bda_addr % base_alignment == 0,
                   "Descriptor heap chunk is not aligned to the heap alignment");
        chunk.mapped = static_cast<std::byte*>(alloc_info.pMappedData);
        VkMemoryPropertyFlags property_flags{};
        vmaGetAllocationMemoryProperties(instance.GetAllocator(), chunk.buffer.allocation,
                                         &property_flags);
        chunk.coherent = property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        SetObjectName(instance.GetDevice(), chunk.buffer.buffer, "DescriptorHeapExtPool: Chunk {}",
                      i);
    }
}

DescriptorHeapExtPool::Reservation DescriptorHeapExtPool::Reserve(u64 resource_bytes,
                                                                  u64 sampler_bytes) {
    resource_bytes = Common::AlignUp(resource_bytes, resource_heap.alignment);
    sampler_bytes = Common::AlignUp(sampler_bytes, sampler_heap.alignment);
    ASSERT_MSG(resource_bytes <= resource_heap.usable && sampler_bytes <= sampler_heap.usable,
               "A descriptor set of {} and {} bytes does not fit a chunk", resource_bytes,
               sampler_bytes);
    if (!has_current || resource_cursor + resource_bytes > resource_heap.usable ||
        sampler_cursor + sampler_bytes > sampler_heap.usable) {
        current = CommitResource();
        resource_cursor = 0;
        sampler_cursor = 0;
        has_current = true;
    }
    // A chunk is shared by every batch recorded while it is current.
    ticks[current] = work_semaphore->CurrentTick();
    const Chunk& chunk = chunks[current];
    const vk::DeviceAddress base = chunk.buffer.bda_addr;
    const auto bind_info = [base](const HeapGeometry& heap) {
        return vk::BindHeapInfoEXT{
            .heapRange =
                {
                    .address = base + heap.offset,
                    .size = heap.size,
                },
            .reservedRangeOffset = heap.usable,
            .reservedRangeSize = heap.reserved,
        };
    };
    const Reservation reservation{
        .resource = chunk.mapped + resource_heap.offset + resource_cursor,
        .sampler = chunk.mapped + sampler_heap.offset + sampler_cursor,
        .resource_offset = static_cast<u32>(resource_cursor),
        .sampler_offset = static_cast<u32>(sampler_cursor),
        .resource_heap = bind_info(resource_heap),
        .sampler_heap = bind_info(sampler_heap),
    };
    resource_cursor += resource_bytes;
    sampler_cursor += sampler_bytes;
    ++reservations_;
    bytes_ += resource_bytes + sampler_bytes;
    return reservation;
}

void DescriptorHeapExtPool::Flush(const Reservation& reservation, u64 resource_bytes,
                                  u64 sampler_bytes) {
    const Chunk& chunk = chunks[current];
    if (chunk.coherent) {
        return;
    }
    if (resource_bytes != 0) {
        vmaFlushAllocation(instance.GetAllocator(), chunk.buffer.allocation,
                           resource_heap.offset + reservation.resource_offset, resource_bytes);
    }
    if (sampler_bytes != 0) {
        vmaFlushAllocation(instance.GetAllocator(), chunk.buffer.allocation,
                           sampler_heap.offset + reservation.sampler_offset, sampler_bytes);
    }
}

DescriptorHeapExtPool::Stats DescriptorHeapExtPool::DrainStats() {
    const Stats out{reservations_, bytes_, chunks.size()};
    reservations_ = bytes_ = 0;
    return out;
}

} // namespace Vulkan
