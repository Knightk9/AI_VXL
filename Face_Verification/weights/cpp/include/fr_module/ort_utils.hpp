#pragma once

#include <array>
#include <string>
#include <utility>

#include <onnxruntime_cxx_api.h>

#include "fr_module/types.hpp"

namespace fr {

double now_seconds();
float bbox_iou(const std::array<float, 4>& a, const std::array<float, 4>& b);

Ort::SessionOptions make_session_options(const PipelineConfig& cfg,
                                         int intra_threads,
                                         std::string& ep_used);

std::string resolve_scrfd_path(const PipelineConfig& cfg, const std::string& custom);
std::string resolve_edgeface_path(const PipelineConfig& cfg, const std::string& custom);
std::pair<std::string, bool> resolve_fas_path(const PipelineConfig& cfg, const std::string& custom_ckpt);

}  // namespace fr

