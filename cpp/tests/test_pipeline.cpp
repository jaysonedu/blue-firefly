#include "check.hpp"
#include "firefly/pipeline.hpp"

using namespace firefly;

int main() {
    const auto gpipe = schedule_pipeline(PipelineSchedule::GPipe, 4, 8, 1, 10.0, 20.0);
    const auto one = schedule_pipeline(PipelineSchedule::OneFOneB, 4, 8, 1, 10.0, 20.0);
    const auto interleaved = schedule_pipeline(PipelineSchedule::Interleaved1F1B, 4, 8, 2, 5.0, 10.0);

    FIREFLY_CHECK(gpipe.ops.size() == 4 * 8 * 2);
    FIREFLY_CHECK(one.ops.size() == gpipe.ops.size());
    FIREFLY_CHECK(interleaved.ops.size() == 4 * 2 * 8 * 2);
    FIREFLY_CHECK(gpipe.inflight_microbatches == 8);
    FIREFLY_CHECK(one.inflight_microbatches == 4);
    FIREFLY_CHECK(interleaved.makespan_us < one.makespan_us);
    FIREFLY_CHECK(interleaved.bubble_fraction < one.bubble_fraction);
    FIREFLY_CHECK(parse_pipeline_schedule("1F1B") == PipelineSchedule::OneFOneB);

    bool saw_backward_before_all_forwards = false;
    double last_forward = 0.0;
    for (const auto& op : one.ops) {
        if (!op.backward) last_forward = std::max(last_forward, op.start_us + op.duration_us);
    }
    for (const auto& op : one.ops) {
        if (op.backward && op.start_us + 1e-9 < last_forward) saw_backward_before_all_forwards = true;
    }
    FIREFLY_CHECK(saw_backward_before_all_forwards);

    std::cout << "[PASS] test_pipeline gpipe=" << gpipe.makespan_us
              << " 1f1b=" << one.makespan_us
              << " interleaved=" << interleaved.makespan_us << "\n";
    return 0;
}
