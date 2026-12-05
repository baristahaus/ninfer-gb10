#include <cstdio>
#include <execinfo.h>
#include "artifact/views.h"

namespace ninfer::artifact {

WeightView bind_view(const ParameterReference& reference, const MaterializedArtifact& materialized,
                     Device device) {
    WeightView out;
    out.shape             = reference.shape;
    std::uint64_t covered = 0;
    for (const auto& part : reference.binding.parts) {
        const bool auto_device = device.type() == DeviceType::None;
        const auto& parent     = (device.type() == DeviceType::CUDA ||
                                  (auto_device && materialized.has_device(part.object)))
                                     ? materialized.device_parent(part.object)
                                     : materialized.host_parent(part.object);
        if (!auto_device && parent.device != device) {
            throw ArtifactError("weight backing device differs");
        }
        if (part.begin >= part.end || part.end > parent.geometry.elements) {
            throw ArtifactError(reference.name + ": invalid materialized region");
        }
        covered = checked_add(covered, part.end - part.begin, reference.name);
        out.parts.push_back({&parent, part.begin, part.end});
    }
    if (!reference.tiered && covered != weight_element_count(out.shape)) {
        std::string shape_text;
        for (const auto extent : out.shape) {
            shape_text += " " + std::to_string(extent);
        }
        void* frames[12];
        const int frame_count = backtrace(frames, 12);
        char** symbols        = backtrace_symbols(frames, frame_count);
        std::string trace;
        for (int i = 2; i < frame_count && i < 8; ++i) {
            trace += std::string(" | ") + symbols[i];
        }
        free(symbols);
        throw ArtifactError(reference.name + ": materialized coverage differs from logical shape" +
                            " (covered " + std::to_string(covered) + " of" + shape_text +
                            ", " + std::to_string(reference.binding.parts.size()) +
                            " parts)" + trace);
    }
    return out;
}

} // namespace ninfer::artifact
