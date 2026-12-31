#include "firefly/pipeline.hpp"

#include <algorithm>
#include <stdexcept>

namespace firefly {

namespace {

struct PendingOp {
    int virtual_stage = 0;
    int microbatch = 0;
    bool backward = false;
};

std::vector<PendingOp> onef_oneb_ops(int depth, int microbatches, int virtual_stage) {
    const int warmup = std::min(microbatches, std::max(0, depth - virtual_stage - 1));
    const int remaining = microbatches - warmup;
    std::vector<PendingOp> ops;
    ops.reserve(static_cast<std::size_t>(2 * microbatches));
    for (int mb = 0; mb < warmup; ++mb) ops.push_back({virtual_stage, mb, false});
    for (int i = 0; i < remaining; ++i) {
        ops.push_back({virtual_stage, warmup + i, false});
        ops.push_back({virtual_stage, i, true});
    }
    for (int mb = remaining; mb < microbatches; ++mb) ops.push_back({virtual_stage, mb, true});
    return ops;
}

int physical_stage(int virtual_stage, int pp_size) {
    return virtual_stage % pp_size;
}

} // namespace

PipelineSchedule parse_pipeline_schedule(const std::string& name) {
    if (name == "gpipe" || name == "GPipe") return PipelineSchedule::GPipe;
    if (name == "1f1b" || name == "1F1B" || name == "OneFOneB") return PipelineSchedule::OneFOneB;
    if (name == "interleaved" || name == "Interleaved1F1B" || name == "interleaved_1f1b") {
        return PipelineSchedule::Interleaved1F1B;
    }
    throw std::invalid_argument("Unknown pipeline schedule: " + name);
}

std::string pipeline_schedule_name(PipelineSchedule schedule) {
    switch (schedule) {
    case PipelineSchedule::GPipe: return "GPipe";
    case PipelineSchedule::OneFOneB: return "1F1B";
    case PipelineSchedule::Interleaved1F1B: return "Interleaved1F1B";
    }
    return "1F1B";
}

PipelineTrace schedule_pipeline(
    PipelineSchedule schedule,
    int pp_size,
    int num_micro_batches,
    int virtual_stages,
    double forward_us,
    double backward_us) {
    if (pp_size < 1 || num_micro_batches < 1) {
        throw std::invalid_argument("pipeline dimensions must be positive");
    }
    const int v = schedule == PipelineSchedule::Interleaved1F1B ? std::max(1, virtual_stages) : 1;
    const int depth = pp_size * v;
    PipelineTrace trace;
    trace.inflight_microbatches = schedule == PipelineSchedule::GPipe
        ? num_micro_batches
        : std::min(num_micro_batches, pp_size) * v;

    std::vector<std::vector<PendingOp>> queues(static_cast<std::size_t>(depth));
    if (schedule == PipelineSchedule::GPipe) {
        for (int s = 0; s < depth; ++s) {
            for (int mb = 0; mb < num_micro_batches; ++mb) queues[static_cast<std::size_t>(s)].push_back({s, mb, false});
            for (int mb = 0; mb < num_micro_batches; ++mb) queues[static_cast<std::size_t>(s)].push_back({s, mb, true});
        }
    } else {
        for (int s = 0; s < depth; ++s) queues[static_cast<std::size_t>(s)] = onef_oneb_ops(depth, num_micro_batches, s);
    }

    std::vector<int> cursor(static_cast<std::size_t>(depth), 0);
    std::vector<double> stage_free(static_cast<std::size_t>(pp_size), 0.0);
    std::vector<double> fwd_done(static_cast<std::size_t>(depth * num_micro_batches), -1.0);
    std::vector<double> bwd_done(static_cast<std::size_t>(depth * num_micro_batches), -1.0);
    const int total_ops = depth * num_micro_batches * 2;
    int completed = 0;
    double gpipe_backward_gate = 0.0;

    auto index = [num_micro_batches](int stage, int mb) {
        return stage * num_micro_batches + mb;
    };

    while (completed < total_ops) {
        int best_vs = -1;
        double best_ready = 0.0;
        for (int vs = 0; vs < depth; ++vs) {
            auto& q = queues[static_cast<std::size_t>(vs)];
            const int at = cursor[static_cast<std::size_t>(vs)];
            if (at >= static_cast<int>(q.size())) continue;
            const PendingOp op = q[static_cast<std::size_t>(at)];
            double ready = stage_free[static_cast<std::size_t>(physical_stage(vs, pp_size))];
            bool blocked = false;
            if (!op.backward) {
                if (vs > 0) {
                    const double prev = fwd_done[static_cast<std::size_t>(index(vs - 1, op.microbatch))];
                    if (prev < 0.0) blocked = true;
                    else ready = std::max(ready, prev);
                }
            } else {
                const double fwd = fwd_done[static_cast<std::size_t>(index(vs, op.microbatch))];
                if (fwd < 0.0) blocked = true;
                else ready = std::max(ready, fwd);
                if (vs + 1 < depth) {
                    const double next = bwd_done[static_cast<std::size_t>(index(vs + 1, op.microbatch))];
                    if (next < 0.0) blocked = true;
                    else ready = std::max(ready, next);
                }
                if (schedule == PipelineSchedule::GPipe) {
                    if (gpipe_backward_gate <= 0.0) blocked = true;
                    else ready = std::max(ready, gpipe_backward_gate);
                }
            }
            if (blocked) continue;
            if (best_vs < 0 || ready < best_ready) {
                best_vs = vs;
                best_ready = ready;
            }
        }

        if (best_vs < 0) {
            if (schedule == PipelineSchedule::GPipe && gpipe_backward_gate <= 0.0) {
                bool forwards_done = true;
                double gate = 0.0;
                for (int mb = 0; mb < num_micro_batches; ++mb) {
                    const double done = fwd_done[static_cast<std::size_t>(index(depth - 1, mb))];
                    if (done < 0.0) forwards_done = false;
                    gate = std::max(gate, done);
                }
                if (forwards_done) {
                    gpipe_backward_gate = gate;
                    continue;
                }
            }
            throw std::runtime_error("pipeline schedule stalled");
        }

        auto& q = queues[static_cast<std::size_t>(best_vs)];
        const int at = cursor[static_cast<std::size_t>(best_vs)];
        const PendingOp op = q[static_cast<std::size_t>(at)];
        const double duration = op.backward ? backward_us : forward_us;
        const double end = best_ready + duration;
        const int phys = physical_stage(best_vs, pp_size);
        stage_free[static_cast<std::size_t>(phys)] = end;
        if (op.backward) bwd_done[static_cast<std::size_t>(index(best_vs, op.microbatch))] = end;
        else fwd_done[static_cast<std::size_t>(index(best_vs, op.microbatch))] = end;
        trace.ops.push_back({phys, best_vs, op.microbatch, op.backward, best_ready, duration});
        trace.makespan_us = std::max(trace.makespan_us, end);
        cursor[static_cast<std::size_t>(best_vs)] = at + 1;
        ++completed;
    }

    const double useful_per_gpu = static_cast<double>(num_micro_batches) * (forward_us + backward_us) * static_cast<double>(v);
    trace.bubble_fraction = std::clamp(1.0 - useful_per_gpu / std::max(trace.makespan_us, 1.0), 0.0, 1.0);
    return trace;
}

} // namespace firefly
