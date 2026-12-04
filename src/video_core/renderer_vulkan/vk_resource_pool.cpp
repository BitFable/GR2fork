// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <optional>
#include <xxhash.h>

#include "common/assert.h"
#include "common/hash.h"
#include "core/emulator_settings.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"

namespace Vulkan {

ResourcePool::ResourcePool(Semaphore* work_semaphore_, std::size_t grow_step_)
    : work_semaphore{work_semaphore_}, grow_step{grow_step_} {}

std::size_t ResourcePool::CommitResource() {
    u64 gpu_tick = work_semaphore->KnownGpuTick();
    const auto search = [this, gpu_tick](std::size_t begin,
                                         std::size_t end) -> std::optional<std::size_t> {
        for (std::size_t iterator = begin; iterator < end; ++iterator) {
            if (gpu_tick >= ticks[iterator]) {
                ticks[iterator] = work_semaphore->CurrentTick();
                return iterator;
            }
        }
        return std::nullopt;
    };

    // Try to find a free resource from the hinted position to the end.
    auto found = search(hint_iterator, ticks.size());
    if (!found) {
        // Refresh semaphore to query updated results
        work_semaphore->Refresh();
        gpu_tick = work_semaphore->KnownGpuTick();
        found = search(hint_iterator, ticks.size());
    }
    if (!found) {
        // Search from beginning to the hinted position.
        found = search(0, hint_iterator);
        if (!found) {
            // Both searches failed, the pool is full; handle it.
            const std::size_t free_resource = ManageOverflow();

            ticks[free_resource] = work_semaphore->CurrentTick();
            found = free_resource;
        }
    }

    // Free iterator is hinted to the resource after the one that's been commited.
    hint_iterator = (*found + 1) % ticks.size();
    return *found;
}

std::size_t ResourcePool::ManageOverflow() {
    const std::size_t old_capacity = ticks.size();
    ticks.resize(old_capacity + grow_step);
    Allocate(old_capacity, old_capacity + grow_step);
    return old_capacity;
}

constexpr std::size_t COMMAND_BUFFER_POOL_SIZE = 4;

CommandPool::CommandPool(const Instance& instance, Semaphore* work_semaphore)
    : ResourcePool{work_semaphore, COMMAND_BUFFER_POOL_SIZE}, instance{instance} {
    const vk::CommandPoolCreateInfo pool_create_info = {
        .flags = vk::CommandPoolCreateFlagBits::eTransient |
                 vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex(),
    };
    const vk::Device device = instance.GetDevice();
    auto [pool_result, pool] = device.createCommandPoolUnique(pool_create_info);
    ASSERT_MSG(pool_result == vk::Result::eSuccess, "Failed to create command pool: {}",
               vk::to_string(pool_result));
    cmd_pool = std::move(pool);
    SetObjectName(device, *cmd_pool, "CommandPool");
}

CommandPool::~CommandPool() = default;

void CommandPool::Allocate(std::size_t begin, std::size_t end) {
    cmd_buffers.resize(end);

    const vk::CommandBufferAllocateInfo buffer_alloc_info = {
        .commandPool = *cmd_pool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = COMMAND_BUFFER_POOL_SIZE,
    };

    const vk::Device device = instance.GetDevice();
    const auto result =
        device.allocateCommandBuffers(&buffer_alloc_info, cmd_buffers.data() + begin);
    ASSERT(result == vk::Result::eSuccess);

    for (std::size_t i = begin; i < end; ++i) {
        SetObjectName(device, cmd_buffers[i], "CommandPool: Command Buffer {}", i);
    }
}

vk::CommandBuffer CommandPool::Commit() {
    const std::size_t index = CommitResource();
    return cmd_buffers[index];
}

PipelineLayoutCache::Layouts PipelineLayoutCache::Acquire(
    std::span<const vk::DescriptorSetLayoutBinding> bindings,
    vk::DescriptorSetLayoutCreateFlags flags, const vk::PushConstantRange& push_constants,
    std::string_view debug_name) {
    // The key is the raw shape: flags, the push range and each binding's
    // index, type, count and stages; equal keys are equal layouts.
    std::string key;
    key.reserve(16 + 16 * bindings.size());
    const auto put = [&](const auto& v) {
        key.append(reinterpret_cast<const char*>(&v), sizeof(v));
    };
    put(static_cast<u32>(flags));
    put(static_cast<u32>(push_constants.stageFlags));
    put(push_constants.offset);
    put(push_constants.size);
    for (const auto& b : bindings) {
        ASSERT(b.pImmutableSamplers == nullptr);
        put(b.binding);
        put(static_cast<u32>(b.descriptorType));
        put(b.descriptorCount);
        put(static_cast<u32>(b.stageFlags));
    }
    std::scoped_lock lock{mutex};
    auto [it, inserted] = layouts.try_emplace(std::move(key));
    if (inserted) {
        const auto device = instance.GetDevice();
        const vk::DescriptorSetLayoutCreateInfo desc_layout_ci = {
            .flags = flags,
            .bindingCount = static_cast<u32>(bindings.size()),
            .pBindings = bindings.data(),
        };
        auto [set_result, set] = device.createDescriptorSetLayoutUnique(desc_layout_ci);
        ASSERT_MSG(set_result == vk::Result::eSuccess,
                   "Failed to create shared descriptor set layout: {}", vk::to_string(set_result));
        const vk::DescriptorSetLayout set_layout = *set;
        const vk::PipelineLayoutCreateInfo layout_info = {
            .setLayoutCount = 1U,
            .pSetLayouts = &set_layout,
            .pushConstantRangeCount = 1U,
            .pPushConstantRanges = &push_constants,
        };
        auto [layout_result, layout] = device.createPipelineLayoutUnique(layout_info);
        ASSERT_MSG(layout_result == vk::Result::eSuccess,
                   "Failed to create shared pipeline layout: {}", vk::to_string(layout_result));
        SetObjectName(device, *layout, "Shared PipelineLayout {}", debug_name);
        vk::UniqueDescriptorUpdateTemplate update_template;
        u32 template_desc_count = 0;
        if (!(flags & vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR) &&
            !bindings.empty()) {
            update_template =
                CreateDescriptorUpdateTemplate(device, bindings, set_layout, template_desc_count);
        }
        it.value() = Entry{std::move(set), std::move(layout), std::move(update_template),
                           template_desc_count};
    }
    return {*it->second.set, *it->second.pipeline, *it->second.update_template,
            it->second.template_desc_count};
}

vk::UniqueDescriptorUpdateTemplate CreateDescriptorUpdateTemplate(
    vk::Device device, std::span<const vk::DescriptorSetLayoutBinding> bindings,
    vk::DescriptorSetLayout set_layout, u32& out_desc_count) {
    out_desc_count = 0;
    boost::container::small_vector<vk::DescriptorUpdateTemplateEntry, 32> entries;
    entries.reserve(bindings.size());
    size_t offset = 0;
    for (const auto& b : bindings) {
        switch (b.descriptorType) {
        case vk::DescriptorType::eUniformBuffer:
        case vk::DescriptorType::eStorageBuffer:
        case vk::DescriptorType::eSampledImage:
        case vk::DescriptorType::eStorageImage:
        case vk::DescriptorType::eCombinedImageSampler:
        case vk::DescriptorType::eSampler:
            break;
        default:
            out_desc_count = 0;
            return {};
        }
        entries.push_back(vk::DescriptorUpdateTemplateEntry{
            .dstBinding = b.binding,
            .dstArrayElement = 0,
            .descriptorCount = b.descriptorCount,
            .descriptorType = b.descriptorType,
            .offset = offset,
            .stride = 24,
        });
        offset += size_t{b.descriptorCount} * 24;
        out_desc_count += b.descriptorCount;
    }
    const vk::DescriptorUpdateTemplateCreateInfo ci{
        .descriptorUpdateEntryCount = static_cast<u32>(entries.size()),
        .pDescriptorUpdateEntries = entries.data(),
        .templateType = vk::DescriptorUpdateTemplateType::eDescriptorSet,
        .descriptorSetLayout = set_layout,
    };
    auto [res, tmpl] = device.createDescriptorUpdateTemplateUnique(ci);
    ASSERT_MSG(res == vk::Result::eSuccess, "Failed to create descriptor update template: {}",
               vk::to_string(res));
    return std::move(tmpl);
}

DescriptorHeap::DescriptorHeap(const Instance& instance, Semaphore* work_semaphore_,
                               std::span<const vk::DescriptorPoolSize> pool_sizes_,
                               u32 descriptor_heap_count_)
    : device{instance.GetDevice()}, work_semaphore{work_semaphore_},
      descriptor_heap_count{descriptor_heap_count_}, pool_sizes{pool_sizes_} {
    CreateDescriptorPool();
    recycle = EmulatorSettings.IsDescHeapRecycle();
}

DescriptorHeap::~DescriptorHeap() {
    // The newest ring entry bounds every recycled set still in flight.
    u64 newest = 0;
    for (const auto& [key, ring] : recycled) {
        if (!ring.empty() && ring.back().tick > newest) {
            newest = ring.back().tick;
        }
    }
    if (newest != 0) {
        work_semaphore->Wait(newest);
    }
    device.destroyDescriptorPool(curr_pool);
    for (const auto [pool, tick] : pending_pools) {
        work_semaphore->Wait(tick);
        device.destroyDescriptorPool(pool);
    }
    for (const auto pool : full_pools) {
        device.destroyDescriptorPool(pool);
    }
}

vk::DescriptorSet DescriptorHeap::Commit(vk::DescriptorSetLayout set_layout) {
    if (recycle) {
        return CommitRecycled(set_layout);
    }
    const u64 set_key = std::bit_cast<u64>(set_layout);
    const auto [it, _] = descriptor_sets.try_emplace(set_key);

    // Check if allocated sets exist and pick one.
    if (!it->second.empty()) {
        const auto desc_set = it->second.back();
        it.value().pop_back();
        return desc_set;
    }

    DescSetBatch desc_sets(DescriptorSetBatch);

    // Attempt to allocate the descriptor set batch.
    auto result = AllocateBatch(set_layout, desc_sets);
    if (result == vk::Result::eSuccess) {
        const auto desc_set = desc_sets.back();
        desc_sets.pop_back();
        it.value() = std::move(desc_sets);
        return desc_set;
    }

    // The pool has run out. Record current tick and place it in pending list.
    ASSERT_MSG(result == vk::Result::eErrorOutOfPoolMemory ||
                   result == vk::Result::eErrorFragmentedPool,
               "Unexpected error during descriptor set allocation: {}", vk::to_string(result));
    pending_pools.emplace_back(curr_pool, work_semaphore->CurrentTick());
    if (const auto [pool, tick] = pending_pools.front(); work_semaphore->IsFree(tick)) {
        curr_pool = pool;
        pending_pools.pop_front();

        const auto reset_result = device.resetDescriptorPool(curr_pool);
        ASSERT_MSG(reset_result == vk::Result::eSuccess,
                   "Unexpected error resetting descriptor pool: {}", vk::to_string(reset_result));
    } else {
        CreateDescriptorPool();
    }

    // Attempt to allocate again with fresh pool.
    result = AllocateBatch(set_layout, desc_sets);
    ASSERT_MSG(result == vk::Result::eSuccess,
               "Unexpected error during descriptor set allocation {}", vk::to_string(result));

    // We've changed pool so also reset descriptor batch cache and content cache.
    descriptor_sets.clear();
    ClearCache();
    const auto desc_set = desc_sets.back();
    desc_sets.pop_back();
    descriptor_sets[set_key] = std::move(desc_sets);
    return desc_set;
}

vk::Result DescriptorHeap::AllocateBatch(vk::DescriptorSetLayout set_layout, DescSetBatch& out) {
    std::array<vk::DescriptorSetLayout, DescriptorSetBatch> layouts;
    layouts.fill(set_layout);
    const vk::DescriptorSetAllocateInfo alloc_info = {
        .descriptorPool = curr_pool,
        .descriptorSetCount = DescriptorSetBatch,
        .pSetLayouts = layouts.data(),
    };
    return device.allocateDescriptorSets(&alloc_info, out.data());
}

vk::DescriptorSet DescriptorHeap::CommitRecycled(vk::DescriptorSetLayout set_layout) {
    auto& ring = recycled[std::bit_cast<u64>(set_layout)];
    ++commits_;
    const u64 gpu_tick = work_semaphore->KnownGpuTick();
    // Skip any front entry whose cache-hit tick hasn't retired yet (bounded scan).
    for (size_t probes = 0, limit = std::min<size_t>(ring.size(), 8);
         probes < limit && ring.front().tick <= gpu_tick; ++probes) {
        const auto front = ring.front();
        if (const auto it = set_to_entry.find(std::bit_cast<u64>(front.set));
            it != set_to_entry.end() && cache_entries[it->second].tick > gpu_tick) {
            ring.pop_front();
            ring.push_back(RecycledSet{front.set, cache_entries[it->second].tick});
            continue;
        }
        break;
    }
    if (ring.empty() || ring.front().tick > gpu_tick) {
        // Nothing retired: a fresh batch goes to the front with tick 0 so it
        // is consumed before any set still in flight.
        DescSetBatch batch(DescriptorSetBatch);
        auto result = AllocateBatch(set_layout, batch);
        if (result != vk::Result::eSuccess) {
            ASSERT_MSG(result == vk::Result::eErrorOutOfPoolMemory ||
                           result == vk::Result::eErrorFragmentedPool,
                       "Unexpected error during descriptor set allocation: {}",
                       vk::to_string(result));
            full_pools.push_back(curr_pool);
            CreateDescriptorPool();
            result = AllocateBatch(set_layout, batch);
            ASSERT_MSG(result == vk::Result::eSuccess,
                       "Unexpected error during descriptor set allocation {}",
                       vk::to_string(result));
        }
        for (const auto set : batch) {
            ring.push_front(RecycledSet{set, 0});
        }
        fresh_ += DescriptorSetBatch;
        live_ += DescriptorSetBatch;
        if (live_ > 16384 && !warned_) {
            warned_ = true;
            LOG_WARNING(Render_Vulkan, "descriptor heap ring holds {} live sets", live_);
        }
    } else {
        ++reused_;
    }
    const vk::DescriptorSet set = ring.front().set;
    EvictSet(set);
    ring.pop_front();
    ring.push_back(RecycledSet{set, work_semaphore->CurrentTick()});
    return set;
}

DescriptorHeap::CommitResult DescriptorHeap::CommitCached(vk::DescriptorSetLayout set_layout,
                                                          std::span<const u8> payload) {
    const u64 set_key = std::bit_cast<u64>(set_layout);
    const u64 payload_hash = XXH3_64bits(payload.data(), payload.size());
    const u64 bucket_key = HashCombine(set_key, payload_hash);

    if (const auto bucket_it = cache_buckets.find(bucket_key); bucket_it != cache_buckets.end()) {
        for (const u32 idx : bucket_it->second) {
            auto& entry = cache_entries[idx];
            if (entry.set_key == set_key && entry.payload_hash == payload_hash &&
                entry.payload.size() == payload.size() &&
                std::memcmp(entry.payload.data(), payload.data(), payload.size()) == 0) {
                entry.tick = work_semaphore->CurrentTick();
                ++commits_;
                ++reused_;
                return {entry.set, true};
            }
        }
    }

    const vk::DescriptorSet set = Commit(set_layout);
    u32 idx;
    if (!free_cache_indices.empty()) {
        idx = free_cache_indices.back();
        free_cache_indices.pop_back();
    } else {
        idx = static_cast<u32>(cache_entries.size());
        cache_entries.emplace_back();
    }
    auto& entry = cache_entries[idx];
    entry.set_key = set_key;
    entry.payload_hash = payload_hash;
    entry.set = set;
    entry.tick = work_semaphore->CurrentTick();
    entry.payload.assign(payload.begin(), payload.end());
    cache_buckets[bucket_key].push_back(idx);
    set_to_entry[std::bit_cast<u64>(set)] = idx;
    return {set, false};
}

void DescriptorHeap::EvictSet(vk::DescriptorSet set) {
    const u64 set_raw = std::bit_cast<u64>(set);
    const auto it = set_to_entry.find(set_raw);
    if (it == set_to_entry.end()) {
        return;
    }
    const u32 idx = it->second;
    set_to_entry.erase(it);
    auto& entry = cache_entries[idx];
    const u64 bucket_key = HashCombine(entry.set_key, entry.payload_hash);
    if (const auto b_it = cache_buckets.find(bucket_key); b_it != cache_buckets.end()) {
        auto& vec = b_it.value();
        vec.erase(std::remove(vec.begin(), vec.end(), idx), vec.end());
        if (vec.empty()) {
            cache_buckets.erase(b_it);
        }
    }
    entry.payload.clear();
    entry.set = VK_NULL_HANDLE;
    entry.set_key = 0;
    free_cache_indices.push_back(idx);
}

void DescriptorHeap::ClearCache() {
    cache_buckets.clear();
    set_to_entry.clear();
    cache_entries.clear();
    free_cache_indices.clear();
}

void DescriptorHeap::Forget(vk::DescriptorSetLayout set_layout) {
    // The forgotten sets stay allocated in their pools until the heap dies.
    const u64 set_key = std::bit_cast<u64>(set_layout);
    for (const auto& entry : cache_entries) {
        if (entry.set_key == set_key && entry.set) {
            EvictSet(entry.set);
        }
    }
    recycled.erase(set_key);
    descriptor_sets.erase(set_key);
}

DescriptorHeap::Stats DescriptorHeap::DrainStats() {
    const Stats out{commits_, reused_, fresh_, live_, full_pools.size() + 1};
    commits_ = reused_ = fresh_ = 0;
    return out;
}

void DescriptorHeap::CreateDescriptorPool() {
    const vk::DescriptorPoolCreateInfo pool_info = {
        .flags = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind,
        .maxSets = descriptor_heap_count,
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    };
    auto [pool_result, pool] = device.createDescriptorPool(pool_info);
    ASSERT_MSG(pool_result == vk::Result::eSuccess, "Failed to create descriptor pool: {}",
               vk::to_string(pool_result));
    curr_pool = pool;
}

} // namespace Vulkan
