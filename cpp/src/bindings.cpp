#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "firefly/collectives.hpp"
#include "firefly/cuda_backend.cuh"
#include "firefly/memory_model.hpp"
#include "firefly/moe.hpp"
#include "firefly/pipeline.hpp"
#include "firefly/profiler.hpp"
#include "firefly/topology.hpp"

namespace py = pybind11;

void bind_kernel_lab(py::module_& m);

PYBIND11_MODULE(_firefly_core, m) {
    m.doc() = "Firefly C++20/CUDA Distributed AI Infrastructure Engine";

    py::enum_<firefly::InterconnectKind>(m, "InterconnectKind")
        .value("NVLink4", firefly::InterconnectKind::NVLink4)
        .value("NVLink3", firefly::InterconnectKind::NVLink3)
        .value("PCIeGen5", firefly::InterconnectKind::PCIeGen5)
        .value("PCIeGen4", firefly::InterconnectKind::PCIeGen4)
        .value("InfiniBandNDR", firefly::InterconnectKind::InfiniBandNDR)
        .value("RoCEv2", firefly::InterconnectKind::RoCEv2)
        .value("SharedMemory", firefly::InterconnectKind::SharedMemory)
        .value("NVLink5", firefly::InterconnectKind::NVLink5)
        .value("InfiniBandXDR", firefly::InterconnectKind::InfiniBandXDR);

    py::enum_<firefly::GpuSku>(m, "GpuSku")
        .value("H100_SXM5_80GB", firefly::GpuSku::H100_SXM5_80GB)
        .value("A100_SXM4_80GB", firefly::GpuSku::A100_SXM4_80GB)
        .value("L40S_48GB", firefly::GpuSku::L40S_48GB)
        .value("RTX_4090_24GB", firefly::GpuSku::RTX_4090_24GB)
        .value("SimulatedCPU", firefly::GpuSku::SimulatedCPU)
        .value("H200_SXM_141GB", firefly::GpuSku::H200_SXM_141GB)
        .value("B200_180GB", firefly::GpuSku::B200_180GB);

    py::enum_<firefly::CollectiveAlgo>(m, "CollectiveAlgo")
        .value("RingAllReduce", firefly::CollectiveAlgo::RingAllReduce)
        .value("RecursiveHalvingDoubling", firefly::CollectiveAlgo::RecursiveHalvingDoubling)
        .value("HierarchicalAllReduce", firefly::CollectiveAlgo::HierarchicalAllReduce)
        .value("Auto", firefly::CollectiveAlgo::Auto);

    py::enum_<firefly::CollectiveOp>(m, "CollectiveOp")
        .value("AllReduce", firefly::CollectiveOp::AllReduce)
        .value("AllGather", firefly::CollectiveOp::AllGather)
        .value("ReduceScatter", firefly::CollectiveOp::ReduceScatter)
        .value("AllToAll", firefly::CollectiveOp::AllToAll);

    py::enum_<firefly::PipelineSchedule>(m, "PipelineSchedule")
        .value("GPipe", firefly::PipelineSchedule::GPipe)
        .value("OneFOneB", firefly::PipelineSchedule::OneFOneB)
        .value("Interleaved1F1B", firefly::PipelineSchedule::Interleaved1F1B);

    m.def("parse_pipeline_schedule", &firefly::parse_pipeline_schedule);
    m.def("pipeline_schedule_name", &firefly::pipeline_schedule_name);

    py::enum_<firefly::ShardingStrategy>(m, "ShardingStrategy")
        .value("DDP", firefly::ShardingStrategy::DDP)
        .value("ZeRO1", firefly::ShardingStrategy::ZeRO1)
        .value("ZeRO2", firefly::ShardingStrategy::ZeRO2)
        .value("ZeRO3_FSDP", firefly::ShardingStrategy::ZeRO3_FSDP);

    py::class_<firefly::GpuHardwareSpec>(m, "GpuHardwareSpec")
        .def(py::init<>())
        .def_readonly("sku", &firefly::GpuHardwareSpec::sku)
        .def_readonly("name", &firefly::GpuHardwareSpec::name)
        .def_readonly("vram_gb", &firefly::GpuHardwareSpec::vram_gb)
        .def_readonly("fp16_tflops", &firefly::GpuHardwareSpec::fp16_tflops)
        .def_readonly("fp32_tflops", &firefly::GpuHardwareSpec::fp32_tflops)
        .def_readonly("hbm_bandwidth_gbps", &firefly::GpuHardwareSpec::hbm_bandwidth_gbps);

    py::class_<firefly::LinkSpec>(m, "LinkSpec")
        .def(py::init<>())
        .def_readonly("src_rank", &firefly::LinkSpec::src_rank)
        .def_readonly("dst_rank", &firefly::LinkSpec::dst_rank)
        .def_readonly("kind", &firefly::LinkSpec::kind)
        .def_readonly("bandwidth_gbps", &firefly::LinkSpec::bandwidth_gbps)
        .def_readonly("latency_us", &firefly::LinkSpec::latency_us);

    py::class_<firefly::ClusterTopology>(m, "ClusterTopology")
        .def(py::init<>())
        .def_readonly("world_size", &firefly::ClusterTopology::world_size)
        .def_readonly("gpus_per_node", &firefly::ClusterTopology::gpus_per_node)
        .def_readonly("gpu", &firefly::ClusterTopology::gpu)
        .def_readonly("intra_node_link", &firefly::ClusterTopology::intra_node_link)
        .def_readonly("inter_node_link", &firefly::ClusterTopology::inter_node_link)
        .def_readonly("links", &firefly::ClusterTopology::links)
        .def_static("build", &firefly::ClusterTopology::build)
        .def_static("parse_gpu_sku", &firefly::ClusterTopology::parse_gpu_sku)
        .def_static("parse_interconnect", &firefly::ClusterTopology::parse_interconnect)
        .def_static("interconnect_name", &firefly::ClusterTopology::interconnect_name)
        .def("link_between", &firefly::ClusterTopology::link_between)
        .def("transfer_time_us", &firefly::ClusterTopology::transfer_time_us);

    py::class_<firefly::TraceEvent>(m, "TraceEvent")
        .def(py::init<>())
        .def_readwrite("rank", &firefly::TraceEvent::rank)
        .def_readwrite("stream", &firefly::TraceEvent::stream)
        .def_readwrite("name", &firefly::TraceEvent::name)
        .def_readwrite("category", &firefly::TraceEvent::category)
        .def_readwrite("start_us", &firefly::TraceEvent::start_us)
        .def_readwrite("duration_us", &firefly::TraceEvent::duration_us)
        .def_readwrite("bytes", &firefly::TraceEvent::bytes)
        .def_readwrite("src_rank", &firefly::TraceEvent::src_rank)
        .def_readwrite("dst_rank", &firefly::TraceEvent::dst_rank)
        .def_readwrite("chunk_id", &firefly::TraceEvent::chunk_id)
        .def_readwrite("step_idx", &firefly::TraceEvent::step_idx);

    py::class_<firefly::TraceRecorder>(m, "TraceRecorder")
        .def(py::init<>())
        .def("record", &firefly::TraceRecorder::record)
        .def("clear", &firefly::TraceRecorder::clear)
        .def("events", &firefly::TraceRecorder::events)
        .def("to_chrome_trace_json", &firefly::TraceRecorder::to_chrome_trace_json);

    py::class_<firefly::CollectivePacket>(m, "CollectivePacket")
        .def_readonly("round", &firefly::CollectivePacket::round)
        .def_readonly("phase", &firefly::CollectivePacket::phase)
        .def_readonly("src_rank", &firefly::CollectivePacket::src_rank)
        .def_readonly("dst_rank", &firefly::CollectivePacket::dst_rank)
        .def_readonly("chunk_id", &firefly::CollectivePacket::chunk_id)
        .def_readonly("bytes", &firefly::CollectivePacket::bytes)
        .def_readonly("start_us", &firefly::CollectivePacket::start_us)
        .def_readonly("duration_us", &firefly::CollectivePacket::duration_us)
        .def_readonly("link_kind", &firefly::CollectivePacket::link_kind)
        .def_readonly("link_bandwidth_gbps", &firefly::CollectivePacket::link_bandwidth_gbps);

    py::class_<firefly::CollectiveRunResult>(m, "CollectiveRunResult")
        .def_readonly("op", &firefly::CollectiveRunResult::op)
        .def_readonly("algorithm", &firefly::CollectiveRunResult::algorithm)
        .def_readonly("world_size", &firefly::CollectiveRunResult::world_size)
        .def_readonly("tensor_elements", &firefly::CollectiveRunResult::tensor_elements)
        .def_readonly("tensor_bytes", &firefly::CollectiveRunResult::tensor_bytes)
        .def_readonly("wall_time_us", &firefly::CollectiveRunResult::wall_time_us)
        .def_readonly("simulated_time_us", &firefly::CollectiveRunResult::simulated_time_us)
        .def_readonly("algbw_gbps", &firefly::CollectiveRunResult::algbw_gbps)
        .def_readonly("busbw_gbps", &firefly::CollectiveRunResult::busbw_gbps)
        .def_readonly("max_abs_error", &firefly::CollectiveRunResult::max_abs_error)
        .def_readonly("passed_verification", &firefly::CollectiveRunResult::passed_verification)
        .def_readonly("packets", &firefly::CollectiveRunResult::packets)
        .def_readonly("trace_events", &firefly::CollectiveRunResult::trace_events);

    py::class_<firefly::BandwidthSweepPoint>(m, "BandwidthSweepPoint")
        .def_readonly("bytes", &firefly::BandwidthSweepPoint::bytes)
        .def_readonly("ring_time_us", &firefly::BandwidthSweepPoint::ring_time_us)
        .def_readonly("ring_algbw_gbps", &firefly::BandwidthSweepPoint::ring_algbw_gbps)
        .def_readonly("ring_busbw_gbps", &firefly::BandwidthSweepPoint::ring_busbw_gbps)
        .def_readonly("tree_time_us", &firefly::BandwidthSweepPoint::tree_time_us)
        .def_readonly("tree_algbw_gbps", &firefly::BandwidthSweepPoint::tree_algbw_gbps)
        .def_readonly("tree_busbw_gbps", &firefly::BandwidthSweepPoint::tree_busbw_gbps)
        .def_readonly("hier_time_us", &firefly::BandwidthSweepPoint::hier_time_us)
        .def_readonly("hier_algbw_gbps", &firefly::BandwidthSweepPoint::hier_algbw_gbps)
        .def_readonly("hier_busbw_gbps", &firefly::BandwidthSweepPoint::hier_busbw_gbps)
        .def_readonly("best_algorithm", &firefly::BandwidthSweepPoint::best_algorithm);

    py::class_<firefly::CollectiveEngine>(m, "CollectiveEngine")
        .def_static("parse_algo", &firefly::CollectiveEngine::parse_algo)
        .def_static("algo_name", &firefly::CollectiveEngine::algo_name)
        .def_static("parse_op", &firefly::CollectiveEngine::parse_op)
        .def_static("op_name", &firefly::CollectiveEngine::op_name)
        .def_static(
            "run_allreduce",
            &firefly::CollectiveEngine::run_allreduce,
            py::call_guard<py::gil_scoped_release>())
        .def_static(
            "run_collective_op",
            &firefly::CollectiveEngine::run_collective_op,
            py::call_guard<py::gil_scoped_release>())
        .def_static("sweep_bandwidth", &firefly::CollectiveEngine::sweep_bandwidth)
        .def_static("select_algorithm", &firefly::CollectiveEngine::select_algorithm);

    py::class_<firefly::ParallelismConfig>(m, "ParallelismConfig")
        .def(py::init<>())
        .def_readwrite("model_params_billions", &firefly::ParallelismConfig::model_params_billions)
        .def_readwrite("num_layers", &firefly::ParallelismConfig::num_layers)
        .def_readwrite("hidden_dim", &firefly::ParallelismConfig::hidden_dim)
        .def_readwrite("num_heads", &firefly::ParallelismConfig::num_heads)
        .def_readwrite("seq_len", &firefly::ParallelismConfig::seq_len)
        .def_readwrite("micro_batch_size", &firefly::ParallelismConfig::micro_batch_size)
        .def_readwrite("num_micro_batches", &firefly::ParallelismConfig::num_micro_batches)
        .def_readwrite("dp_size", &firefly::ParallelismConfig::dp_size)
        .def_readwrite("tp_size", &firefly::ParallelismConfig::tp_size)
        .def_readwrite("pp_size", &firefly::ParallelismConfig::pp_size)
        .def_readwrite("strategy", &firefly::ParallelismConfig::strategy)
        .def_readwrite("collective_algo", &firefly::ParallelismConfig::collective_algo)
        .def_readwrite("activation_checkpointing", &firefly::ParallelismConfig::activation_checkpointing)
        .def_readwrite("mixed_precision_bf16", &firefly::ParallelismConfig::mixed_precision_bf16)
        .def_readwrite("overlap_comm_backward", &firefly::ParallelismConfig::overlap_comm_backward)
        .def_readwrite("pipeline_schedule", &firefly::ParallelismConfig::pipeline_schedule)
        .def_readwrite("virtual_pipeline_stages", &firefly::ParallelismConfig::virtual_pipeline_stages);

    py::class_<firefly::MemoryBreakdown>(m, "MemoryBreakdown")
        .def_readonly("strategy", &firefly::MemoryBreakdown::strategy)
        .def_readonly("weights_gb", &firefly::MemoryBreakdown::weights_gb)
        .def_readonly("gradients_gb", &firefly::MemoryBreakdown::gradients_gb)
        .def_readonly("optimizer_states_gb", &firefly::MemoryBreakdown::optimizer_states_gb)
        .def_readonly("activations_gb", &firefly::MemoryBreakdown::activations_gb)
        .def_readonly("comm_buffers_gb", &firefly::MemoryBreakdown::comm_buffers_gb)
        .def_readonly("total_gb", &firefly::MemoryBreakdown::total_gb)
        .def_readonly("vram_capacity_gb", &firefly::MemoryBreakdown::vram_capacity_gb)
        .def_readonly("fits_in_vram", &firefly::MemoryBreakdown::fits_in_vram)
        .def_readonly("headroom_gb", &firefly::MemoryBreakdown::headroom_gb)
        .def_readonly("comm_volume_gb_per_step", &firefly::MemoryBreakdown::comm_volume_gb_per_step);

    py::class_<firefly::RooflinePoint>(m, "RooflinePoint")
        .def_readonly("label", &firefly::RooflinePoint::label)
        .def_readonly("arithmetic_intensity_flop_per_byte", &firefly::RooflinePoint::arithmetic_intensity_flop_per_byte)
        .def_readonly("achieved_tflops", &firefly::RooflinePoint::achieved_tflops)
        .def_readonly("peak_tflops", &firefly::RooflinePoint::peak_tflops)
        .def_readonly("ridge_point_flop_per_byte", &firefly::RooflinePoint::ridge_point_flop_per_byte)
        .def_readonly("regime", &firefly::RooflinePoint::regime);

    py::class_<firefly::TrainingStepSimulation>(m, "TrainingStepSimulation")
        .def_readonly("config", &firefly::TrainingStepSimulation::config)
        .def_readonly("memory", &firefly::TrainingStepSimulation::memory)
        .def_readonly("strategy_comparisons", &firefly::TrainingStepSimulation::strategy_comparisons)
        .def_readonly("roofline", &firefly::TrainingStepSimulation::roofline)
        .def_readonly("forward_time_us", &firefly::TrainingStepSimulation::forward_time_us)
        .def_readonly("backward_time_us", &firefly::TrainingStepSimulation::backward_time_us)
        .def_readonly("comm_time_us", &firefly::TrainingStepSimulation::comm_time_us)
        .def_readonly("exposed_comm_time_us", &firefly::TrainingStepSimulation::exposed_comm_time_us)
        .def_readonly("optimizer_time_us", &firefly::TrainingStepSimulation::optimizer_time_us)
        .def_readonly("bubble_time_us", &firefly::TrainingStepSimulation::bubble_time_us)
        .def_readonly("total_step_time_us", &firefly::TrainingStepSimulation::total_step_time_us)
        .def_readonly("pipeline_bubble_fraction", &firefly::TrainingStepSimulation::pipeline_bubble_fraction)
        .def_readonly("pipeline_schedule", &firefly::TrainingStepSimulation::pipeline_schedule)
        .def_readonly("mfu_percent", &firefly::TrainingStepSimulation::mfu_percent)
        .def_readonly("tokens_per_second", &firefly::TrainingStepSimulation::tokens_per_second)
        .def_readonly("trace_events", &firefly::TrainingStepSimulation::trace_events);

    py::class_<firefly::MemoryAndTrainingModel>(m, "MemoryAndTrainingModel")
        .def_static("parse_strategy", &firefly::MemoryAndTrainingModel::parse_strategy)
        .def_static("strategy_name", &firefly::MemoryAndTrainingModel::strategy_name)
        .def_static("compute_memory_breakdown", &firefly::MemoryAndTrainingModel::compute_memory_breakdown)
        .def_static(
            "simulate_training_step",
            &firefly::MemoryAndTrainingModel::simulate_training_step,
            py::call_guard<py::gil_scoped_release>());

    py::class_<firefly::cuda::CudaDeviceInfo>(m, "CudaDeviceInfo")
        .def_readonly("device_id", &firefly::cuda::CudaDeviceInfo::device_id)
        .def_readonly("name", &firefly::cuda::CudaDeviceInfo::name)
        .def_readonly("total_vram_gb", &firefly::cuda::CudaDeviceInfo::total_vram_gb)
        .def_readonly("sm_count", &firefly::cuda::CudaDeviceInfo::sm_count)
        .def_readonly("compute_capability_major", &firefly::cuda::CudaDeviceInfo::compute_capability_major)
        .def_readonly("compute_capability_minor", &firefly::cuda::CudaDeviceInfo::compute_capability_minor)
        .def_readonly("memory_clock_mhz", &firefly::cuda::CudaDeviceInfo::memory_clock_mhz)
        .def_readonly("memory_bus_width_bits", &firefly::cuda::CudaDeviceInfo::memory_bus_width_bits);

    py::class_<firefly::cuda::CudaKernelBenchResult>(m, "CudaKernelBenchResult")
        .def_readonly("cuda_available", &firefly::cuda::CudaKernelBenchResult::cuda_available)
        .def_readonly("backend", &firefly::cuda::CudaKernelBenchResult::backend)
        .def_readonly("elements", &firefly::cuda::CudaKernelBenchResult::elements)
        .def_readonly("kernel_time_ms", &firefly::cuda::CudaKernelBenchResult::kernel_time_ms)
        .def_readonly("achieved_bandwidth_gbps", &firefly::cuda::CudaKernelBenchResult::achieved_bandwidth_gbps)
        .def_readonly("achieved_tflops", &firefly::cuda::CudaKernelBenchResult::achieved_tflops)
        .def_readonly("message", &firefly::cuda::CudaKernelBenchResult::message);

    m.def("is_cuda_compiled", &firefly::cuda::is_cuda_compiled);
    m.def("probe_cuda_devices", &firefly::cuda::probe_devices);
    m.def("run_cuda_ring_reduce_benchmark", &firefly::cuda::run_cuda_ring_reduce_benchmark);
    m.def("run_cuda_roofline_gemm_benchmark", &firefly::cuda::run_cuda_roofline_gemm_benchmark);

    py::class_<firefly::MoeConfig>(m, "MoeConfig")
        .def(py::init<>())
        .def_readwrite("num_experts", &firefly::MoeConfig::num_experts)
        .def_readwrite("top_k", &firefly::MoeConfig::top_k)
        .def_readwrite("expert_parallel", &firefly::MoeConfig::expert_parallel)
        .def_readwrite("num_layers", &firefly::MoeConfig::num_layers)
        .def_readwrite("hidden_dim", &firefly::MoeConfig::hidden_dim)
        .def_readwrite("expert_ffn_dim", &firefly::MoeConfig::expert_ffn_dim)
        .def_readwrite("micro_batch_size", &firefly::MoeConfig::micro_batch_size)
        .def_readwrite("seq_len", &firefly::MoeConfig::seq_len)
        .def_readwrite("mixed_precision_bf16", &firefly::MoeConfig::mixed_precision_bf16)
        .def_readwrite("capacity_factor", &firefly::MoeConfig::capacity_factor);

    py::class_<firefly::MoeEstimate>(m, "MoeEstimate")
        .def_readonly("experts_per_rank", &firefly::MoeEstimate::experts_per_rank)
        .def_readonly("expert_params_billions", &firefly::MoeEstimate::expert_params_billions)
        .def_readonly("active_params_billions", &firefly::MoeEstimate::active_params_billions)
        .def_readonly("expert_weights_gb", &firefly::MoeEstimate::expert_weights_gb)
        .def_readonly("dispatch_bytes", &firefly::MoeEstimate::dispatch_bytes)
        .def_readonly("alltoall_time_us", &firefly::MoeEstimate::alltoall_time_us)
        .def_readonly("expert_compute_us", &firefly::MoeEstimate::expert_compute_us)
        .def_readonly("step_comm_us", &firefly::MoeEstimate::step_comm_us)
        .def_readonly("step_compute_us", &firefly::MoeEstimate::step_compute_us)
        .def_readonly("tokens_per_expert", &firefly::MoeEstimate::tokens_per_expert)
        .def_readonly("capacity_tokens", &firefly::MoeEstimate::capacity_tokens)
        .def_readonly("imbalance", &firefly::MoeEstimate::imbalance)
        .def_readonly("fits_capacity", &firefly::MoeEstimate::fits_capacity)
        .def_readonly("bottleneck", &firefly::MoeEstimate::bottleneck);

    m.def(
        "estimate_moe",
        &firefly::estimate_moe,
        py::call_guard<py::gil_scoped_release>());

    bind_kernel_lab(m);
}
