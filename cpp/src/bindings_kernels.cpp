#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "firefly/kernel_lab.hpp"

namespace py = pybind11;
using namespace firefly::kernels;

void bind_kernel_lab(py::module_& m) {
    py::class_<KernelResult>(m, "KernelResult")
        .def_readonly("id", &KernelResult::id)
        .def_readonly("name", &KernelResult::name)
        .def_readonly("technique", &KernelResult::technique)
        .def_readonly("device", &KernelResult::device)
        .def_readonly("shape", &KernelResult::shape)
        .def_readonly("time_ms", &KernelResult::time_ms)
        .def_readonly("gflops", &KernelResult::gflops)
        .def_readonly("bandwidth_gbps", &KernelResult::bandwidth_gbps)
        .def_readonly("arithmetic_intensity", &KernelResult::arithmetic_intensity)
        .def_readonly("max_abs_error", &KernelResult::max_abs_error)
        .def_readonly("verified", &KernelResult::verified);

    py::class_<KernelSuiteResult>(m, "KernelSuiteResult")
        .def_readonly("device", &KernelSuiteResult::device)
        .def_readonly("device_name", &KernelSuiteResult::device_name)
        .def_readonly("results", &KernelSuiteResult::results);

    m.def(
        "run_kernel_suite",
        [](int gemm_dim, int rows, int cols, int iterations, bool prefer_cuda) {
            KernelSuiteConfig cfg{gemm_dim, rows, cols, iterations, prefer_cuda};
            py::gil_scoped_release release;
            return run_kernel_suite(cfg);
        },
        py::arg("gemm_dim") = 1024, py::arg("rows") = 4096, py::arg("cols") = 4096,
        py::arg("iterations") = 10, py::arg("prefer_cuda") = true);
}
