#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>
namespace makoxc {
constexpr int CELL_G = 128; // grid points per cell row (multiple of the 8-row MMA tile)
constexpr int CELL_K = 32;  // AO columns per MAC (multiple of the 4/8 MMA tile)
constexpr int TILE = 32;    // density / potential MAC edge
constexpr int CELL_SIZE = CELL_G * CELL_K;

#define CU(x)                                                                                                          \
  do {                                                                                                                 \
    cudaError_t e_ = (x);                                                                                              \
    if (e_ != cudaSuccess)                                                                                             \
      throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + " " + cudaGetErrorString(e_)); \
  } while (0)

template<class T> class DArray { // owning device array
public:
  DArray() = default;
  explicit DArray(size_t n) { alloc(n); }
  explicit DArray(const std::vector<T>& h) { upload(h); }
  DArray(const DArray&) = delete;
  DArray& operator=(const DArray&) = delete;
  ~DArray() { if (p_) cudaFree(p_); }
  void alloc(size_t n) {
    if (n <= cap_) { n_ = n; return; }
    if (p_) cudaFree(p_);
    p_ = nullptr; cap_ = 0;
    CU(cudaMalloc((void**)&p_, n * sizeof(T)));
    n_ = cap_ = n;
  }
  void upload(const std::vector<T>& h) {
    alloc(h.size() ? h.size() : 1);
    if (h.size()) CU(cudaMemcpy(p_, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> h(n_);
    if (n_) CU(cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
  void zero() { if (n_) CU(cudaMemset(p_, 0, n_ * sizeof(T))); }
  T* get() const { return p_; }
  size_t size() const { return n_; }
private:
  T* p_ = nullptr;
  size_t n_ = 0, cap_ = 0;
};
inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace makoxc
