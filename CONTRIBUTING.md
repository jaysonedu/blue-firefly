# Contributing to Firefly

Thank you for checking out **Firefly**! This project is structured as a clean, reproducible ML systems & distributed training engineering repository.

## Development Environment

### Prerequisites
- **C++20 compiler**: MSVC 2022 (`cl.exe`), GCC 11+, or Clang 14+
- **CMake**: 3.20+
- **Python**: 3.10–3.12 (`pip`, `venv`)
- **Node.js**: 20+ (for the React + TypeScript Observatory UI)
- **Optional**: CUDA Toolkit 12.x (`nvcc`) and NCCL (Linux) for GPU kernel compilation and multi-GPU execution

### Local Setup

1. **Python virtual environment & native C++ extension**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -c constraints.txt -e ".[dev]"
   ```
   *(On Linux/macOS: `source .venv/bin/activate && pip install -c constraints.txt -e ".[dev]"`)*

2. **Build & test C++ core directly via CMake**
   ```powershell
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release
   ctest --test-dir build --output-on-failure
   ```
   To enable CUDA kernel compilation on systems with an NVIDIA GPU / CUDA Toolkit:
   ```bash
   cmake -S . -B build -DFIREFLY_ENABLE_CUDA=ON
   ```

3. **Run Python test suite**
   ```bash
   pytest -v
   ```

4. **Frontend Observatory UI**
   ```bash
   cd web
   npm install
   npm run dev
   ```

Report suspected vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Commit & Documentation Conventions

We use [Conventional Commits](https://www.conventionalcommits.org/):
- `feat(cpp): ...` — C++20 engine or collective algorithms
- `feat(cuda): ...` — CUDA kernels and GPU backend
- `feat(python): ...` — Python bindings, PyTorch distributed runner, FastAPI telemetry
- `feat(ui): ...` — React/TypeScript observatory components
- `docs: ...` — Architecture notes, mathematical derivations, guides
- `feat: ...` — Cross-cutting features such as container images and CLI entry points
- `test: ...` — Unit, integration, and numerical accuracy tests
- `ci: ...` — GitHub Actions workflows and build automation
