#pragma once

#include <string>
#include <vector>

namespace firefly {

enum class PipelineSchedule {
    GPipe,
    OneFOneB,
    Interleaved1F1B
};

struct PipelineOp {
    int stage = 0;
    int virtual_stage = 0;
    int microbatch = 0;
    bool backward = false;
    double start_us = 0.0;
    double duration_us = 0.0;
};

struct PipelineTrace {
    std::vector<PipelineOp> ops;
    double makespan_us = 0.0;
    double bubble_fraction = 0.0;
    int inflight_microbatches = 1;
};

PipelineSchedule parse_pipeline_schedule(const std::string& name);
std::string pipeline_schedule_name(PipelineSchedule schedule);

/// Builds a dependency-respecting pipeline trace for GPipe, 1F1B, or
/// interleaved 1F1B. `virtual_stages` is ignored unless the schedule is interleaved.
PipelineTrace schedule_pipeline(
    PipelineSchedule schedule,
    int pp_size,
    int num_micro_batches,
    int virtual_stages,
    double forward_us,
    double backward_us);

} // namespace firefly
