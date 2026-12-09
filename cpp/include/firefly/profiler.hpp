#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace firefly {

struct TraceEvent {
    int rank = 0;
    std::string stream = "compute";
    std::string name;
    std::string category;
    double start_us = 0.0;
    double duration_us = 0.0;
    std::size_t bytes = 0;
    int src_rank = -1;
    int dst_rank = -1;
    int chunk_id = -1;
    int step_idx = 0;
};

class TraceRecorder {
public:
    void record(TraceEvent event);
    void clear();
    std::vector<TraceEvent> events() const;
    std::string to_chrome_trace_json() const;

private:
    mutable std::mutex mutex_;
    std::vector<TraceEvent> events_;
};

} // namespace firefly
