// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_heap_ext.h"

#include <array>
#include <memory>
#include <span>
#include <string_view>
#include <boost/container/small_vector.hpp>

namespace Shader {
struct Info;
struct PushData;
} // namespace Shader

namespace Vulkan {

static constexpr auto AllGraphicsStageBits =
    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eTessellationControl |
    vk::ShaderStageFlagBits::eTessellationEvaluation | vk::ShaderStageFlagBits::eGeometry |
    vk::ShaderStageFlagBits::eFragment;

class Instance;
class Scheduler;
class DescriptorHeap;
class PipelineLayoutCache;

[[noreturn]] void DescWriteOverflow();

/// How a pipeline hands set 0 to the shader.
enum class DescriptorPath : u8 {
    Push,   ///< vkCmdPushDescriptorSet.
    Heap,   ///< A set from the DescriptorHeap, updated with vkUpdateDescriptorSets.
    Buffer, ///< Raw descriptors written into a descriptor buffer chunk.
    /// Raw descriptors written into the chunk of a sampler heap and a resource heap.
    HeapExt,
};

class Pipeline {
public:
    Pipeline(const Instance& instance, Scheduler& scheduler, DescriptorHeap& desc_heap,
             const Shader::Profile& profile, vk::PipelineCache pipeline_cache,
             PipelineLayoutCache* layouts, bool is_compute = false);
    virtual ~Pipeline();

    vk::Pipeline Handle() const noexcept {
        return *pipeline;
    }

    vk::PipelineLayout GetLayout() const noexcept {
        return pipeline_layout;
    }

    auto GetStages() const {
        static_assert(static_cast<u32>(Shader::SwStage::Compute) == Shader::MaxStageTypes - 1);
        if (is_compute) {
            return std::span{stages.cend() - 1, stages.cend()};
        } else {
            return std::span{stages.cbegin(), stages.cend() - 1};
        }
    }

    const Shader::Info& GetStage(Shader::SwStage stage) const noexcept {
        return *stages[u32(stage)];
    }

    bool IsCompute() const {
        return is_compute;
    }

    DescriptorPath GetDescriptorPath() const noexcept {
        return descriptor_path;
    }
    bool UsesPushDescriptors() const noexcept {
        return descriptor_path == DescriptorPath::Push;
    }
    bool UsesDescriptorHeap() const noexcept {
        return descriptor_path == DescriptorPath::Heap;
    }
    bool UsesDescriptorBuffer() const noexcept {
        return descriptor_path == DescriptorPath::Buffer;
    }
    bool UsesDescriptorHeapExt() const noexcept {
        return descriptor_path == DescriptorPath::HeapExt;
    }
    /// Whether any set-0 binding is a descriptor array (a mip fallback image).
    bool HasDescriptorArrays() const noexcept {
        return has_desc_arrays;
    }

    static constexpr u32 NUM_DESCRIPTOR_WRITES = 128;

    /// Value-initialised once: the fill sites overwrite every field but sType, pNext
    /// and pTexelBufferView, which stay constant; entries past size() are unreachable.
    class DescriptorWrites {
    public:
        void clear() noexcept {
            count = 0;
        }
        std::size_t size() const noexcept {
            return count;
        }
        vk::WriteDescriptorSet* data() noexcept {
            return writes.data();
        }
        /// Fails closed: DescWriteOverflow aborts, so overflow never returns.
        vk::WriteDescriptorSet& Next() noexcept {
            if (count >= NUM_DESCRIPTOR_WRITES) [[unlikely]] {
                DescWriteOverflow();
            }
            return writes[count++];
        }
        void push_back(const vk::WriteDescriptorSet& w) noexcept {
            Next() = w;
        }

    private:
        std::array<vk::WriteDescriptorSet, NUM_DESCRIPTOR_WRITES> writes{};
        u32 count{};
    };

    // buffer_info_n / image_info_n: the rasterizer's info array extents this
    // bind filled, which the flat descriptor delta checks against its plan.
    void BindResources(std::span<vk::WriteDescriptorSet> set_writes,
                       const Shader::PushData& push_data, u32 buffer_info_n,
                       u32 image_info_n) const;

    // bind_write_plan: the set-0 write list of a bind is a pure function of
    // the stage lists (binding numbers, counts, types and the fixed slots of
    // the rasterizer's info arrays), so the rasterizer builds it once from a
    // rejection-free bind and hands it back in place of a rebuilt list. Its
    // entries are mutable: the heap leg stamps dstSet into them each bind, so
    // nothing may compare them byte for byte. Ineligible when an image array's
    // count follows the T# (DynamicIndex).
    struct BindWritePlan {
        std::unique_ptr<vk::WriteDescriptorSet[]> writes;
        u32 count{};
        enum : u8 { Unbuilt, Ready, Ineligible } state{Unbuilt};
        // desc_delta_flat: the writes tile buffer_infos[0..buffer_descs) then
        // image_infos[0..image_descs) in order, every descriptorCount in
        // 1..63 and the total <= 63; first_desc[w] is the flat index of
        // write w's first descriptor. Set only when that tiling was verified.
        bool flat{};
        u32 buffer_descs{};
        u32 image_descs{};
        const u8* buffer_base{};
        const u8* image_base{};
        std::array<u8, 64> first_desc{};
    };
    mutable BindWritePlan bind_plan;
    // findimg_slot_hint: the memo entry each image binding ordinal's T# last
    // matched or populated, 0xFFFF none. Never serialized.
    static constexpr u32 kImageMemoHints = 32;
    mutable std::array<u16, kImageMemoHints> image_memo_hint;

protected:
    [[nodiscard]] std::string GetDebugString() const;
    /// Picks the descriptor path of a pipeline whose set 0 holds count descriptors.
    [[nodiscard]] DescriptorPath SelectDescriptorPath(u32 count) const;
    /// Takes the pipeline's layouts from the shared cache, or creates owned ones, shaped for the
    /// descriptor path.
    void AssignLayouts(std::span<const vk::DescriptorSetLayoutBinding> bindings,
                       const vk::PushConstantRange& push_constants, std::string_view debug_name);
    /// Creation flags the descriptor path requires of the pipeline.
    [[nodiscard]] vk::PipelineCreateFlags DescriptorPipelineFlags() const noexcept {
        return UsesDescriptorBuffer() ? vk::PipelineCreateFlagBits::eDescriptorBufferEXT
                                      : vk::PipelineCreateFlags{};
    }

    /// Creation flags2 the descriptor heap path requires of the pipeline.
    [[nodiscard]] static vk::PipelineCreateFlags2CreateInfo DescriptorHeapFlags(
        const void* next = nullptr) noexcept {
        return {
            .pNext = next,
            .flags = vk::PipelineCreateFlagBits2::eDescriptorHeapEXT,
        };
    }

    const Instance& instance;
    Scheduler& scheduler;
    DescriptorHeap& desc_heap;
    const Shader::Profile& profile;
    vk::UniquePipeline pipeline;
    PipelineLayoutCache* layouts;
    vk::PipelineLayout pipeline_layout{};
    vk::DescriptorSetLayout desc_layout{};
    vk::UniquePipelineLayout owned_pipeline_layout;
    vk::UniqueDescriptorSetLayout owned_desc_layout;
    std::array<const Shader::Info*, Shader::MaxStageTypes> stages{};
    DescriptorPath descriptor_path{DescriptorPath::Heap};
    DescriptorBufferLayout descriptor_buffer_layout;
    DescriptorHeapExtLayout descriptor_heap_ext_layout;
    bool has_desc_arrays{};
    bool is_compute;
    // maintenance6 entry points skip the runtime's forwarding wrappers.
    const bool direct_push;

private:
    /// Writes set_writes into a fresh descriptor buffer reservation and binds it as set 0.
    void BindDescriptorBuffer(vk::PipelineBindPoint bind_point,
                              std::span<const vk::WriteDescriptorSet> set_writes) const;

    /// Writes set_writes into a fresh reservation of the descriptor heaps and pushes it, with
    /// push_data, as the data of the pipeline.
    void BindDescriptorHeapExt(const Shader::PushData& push_data,
                               std::span<const vk::WriteDescriptorSet> set_writes) const;
};

} // namespace Vulkan
