#include "check.hpp"
#include "firefly/kernel_lab.hpp"

#include <stdexcept>

using namespace firefly::kernels;

int main() {
    // Non-multiple-of-tile shapes exercise the boundary handling.
    for (bool cuda : {false, true}) {
        const auto suite = run_kernel_suite({100, 37, 301, 2, cuda});
        FIREFLY_CHECK(suite.results.size() == kernel_catalog().size());
        for (const auto& r : suite.results) {
            std::cout << suite.device << " " << r.id << " " << r.time_ms << " ms err=" << r.max_abs_error << "\n";
            FIREFLY_CHECK(r.verified);
            FIREFLY_CHECK(r.gflops > 0.0 && r.bandwidth_gbps > 0.0);
        }
    }
    bool threw = false;
    try {
        (void)run_kernel_suite({0, 1, 1, 1, false});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    FIREFLY_CHECK(threw);
    return 0;
}
