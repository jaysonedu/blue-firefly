#pragma once

// Keep assert() active in Release builds so the suites actually verify results.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>

#define FIREFLY_CHECK(cond)                                                        \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << __FILE__ << ":" << __LINE__ << ": check failed: " #cond "\n"; \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

#define FIREFLY_CHECK_NEAR(a, b, tol) FIREFLY_CHECK(std::abs((a) - (b)) <= (tol))
