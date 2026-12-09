#include "firefly/profiler.hpp"

#include <sstream>

namespace firefly {

namespace {
std::string escape_json(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char c : input) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += c; break;
        }
    }
    return out;
}
} // namespace

void TraceRecorder::record(TraceEvent event) {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back(std::move(event));
}

void TraceRecorder::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
}

std::vector<TraceEvent> TraceRecorder::events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return events_;
}

std::string TraceRecorder::to_chrome_trace_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ostringstream oss;
    oss << "{\"traceEvents\":[";
    for (std::size_t i = 0; i < events_.size(); ++i) {
        const auto& ev = events_[i];
        if (i > 0) oss << ',';
        oss << "{"
            << "\"name\":\"" << escape_json(ev.name) << "\","
            << "\"cat\":\"" << escape_json(ev.category) << "\","
            << "\"ph\":\"X\","
            << "\"ts\":" << ev.start_us << ","
            << "\"dur\":" << ev.duration_us << ","
            << "\"pid\":" << ev.rank << ","
            << "\"tid\":\"" << escape_json(ev.stream) << "\","
            << "\"args\":{"
            << "\"bytes\":" << ev.bytes << ","
            << "\"src_rank\":" << ev.src_rank << ","
            << "\"dst_rank\":" << ev.dst_rank << ","
            << "\"chunk_id\":" << ev.chunk_id << ","
            << "\"step\":" << ev.step_idx
            << "}"
            << "}";
    }
    oss << "],\"displayTimeUnit\":\"us\"}";
    return oss.str();
}

} // namespace firefly
