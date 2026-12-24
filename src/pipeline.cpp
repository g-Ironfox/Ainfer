#include "ainfer/pipeline.h"
#include "ainfer/nanbeige_pipeline.h"
#include "ainfer/qwen35_pipeline.h"
#include "ainfer/minicpm5_pipeline.h"
#include "ainfer/lfm2moe_pipeline.h"
#include <stdexcept>
namespace ainfer {
PipelineFamily detect_pipeline_family(const Gguf& file) {
    const auto* arch=file.find("general.architecture");
    if (!arch) throw std::runtime_error("GGUF is missing general.architecture");
    const auto& name=arch->text();
    if (name=="nanbeige") return PipelineFamily::nanbeige;
    if (name=="qwen35") return PipelineFamily::qwen35;
    if (name=="minicpm5_moe") return PipelineFamily::minicpm5_moe;
    if (name=="lfm2moe") return PipelineFamily::lfm2moe;
    return PipelineFamily::unsupported;
}
std::unique_ptr<InferencePipeline> create_pipeline(const Gguf& file,size_t context,size_t threads,
                                                   const std::filesystem::path& trace) {
    switch (detect_pipeline_family(file)) {
    case PipelineFamily::nanbeige:
        return std::make_unique<NanbeigePipeline>(file,context,threads,trace);
    case PipelineFamily::qwen35:
        return std::make_unique<Qwen35Pipeline>(file,context,threads,trace);
    case PipelineFamily::minicpm5_moe:
        return std::make_unique<MiniCPM5Pipeline>(file,context,threads,trace);
    case PipelineFamily::lfm2moe:
        return std::make_unique<Lfm2MoePipeline>(file,context,threads,trace);
    case PipelineFamily::unsupported:
        throw std::runtime_error("no inference pipeline registered for GGUF architecture: "+file.get("general.architecture").text());
    }
    throw std::runtime_error("invalid pipeline family");
}
} // namespace ainfer
