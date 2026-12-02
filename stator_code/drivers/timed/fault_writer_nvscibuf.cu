#include <cuda.h>
#include <cuda_runtime.h>

#include "nvsci-ipc.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr std::uint64_t kBytes = 2ULL << 20U;

long long now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<long long>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

__global__ void zero_words(std::uint32_t* data, std::uint64_t words) {
  const std::uint64_t thread =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (thread < words) data[thread] = 0U;
}

cudaError_t zero(void* address) {
  const std::uint64_t words = kBytes / sizeof(std::uint32_t);
  zero_words<<<static_cast<unsigned>((words + 255) / 256), 256>>>(
      static_cast<std::uint32_t*>(address), words);
  return cudaDeviceSynchronize();
}

bool ok(CUresult status) { return status == CUDA_SUCCESS; }

const char* name_of(CUresult status) {
  const char* text = nullptr;
  cuGetErrorName(status, &text);
  return text != nullptr ? text : "?";
}

void log_line(const std::string& line) {
  std::printf("LOG %s\n", line.c_str());
  std::fflush(stdout);
}

int nvsci(const char* endpoint, long long started) {
  NvSciError e = NvSciIpcInit();
  if (e != NvSciError_Success) {
    log_line("NvSciIpcInit " + nvsci_share::hex(e));
    return 3;
  }
  NvSciBufModule module = nullptr;
  if ((e = NvSciBufModuleOpen(&module)) != NvSciError_Success) {
    log_line("NvSciBufModuleOpen " + nvsci_share::hex(e));
    return 3;
  }
  CUdevice device = 0;
  CUuuid uuid{};
  NvSciRmGpuId gpu{};
  if (!ok(cuDeviceGet(&device, 0)) || !ok(cuDeviceGetUuid(&uuid, device))) {
    log_line("cuDeviceGetUuid failed");
    return 3;
  }
  std::memcpy(gpu.bytes, uuid.bytes, sizeof gpu.bytes);
  log_line("nvsci receiver (writer): descriptors after CUDA started, before the endpoint: " +
           nvsci_share::census_text(nvsci_share::fd_census()));
  nvsci_share::Received received;
  const char* failure = "CUDA_SUCCESS";
  std::vector<CUexternalMemory> imports;
  std::vector<CUdeviceptr> objects;
  size_t cpu_refused = 0;
  size_t readwrite = 0;
  if (!nvsci_share::receive(endpoint, module, gpu, 300.0, received, log_line)) {
    failure = "nvsci_receive";
  }
  for (size_t i = 0; std::strcmp(failure, "CUDA_SUCCESS") == 0 && i < received.fds.size(); ++i) {
    const int fd = received.fds[i];
    void* cpu = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int cpu_errno = cpu == MAP_FAILED ? errno : 0;
    if (cpu == MAP_FAILED) {
      if (cpu_errno == EACCES) ++cpu_refused;
    } else {
      munmap(cpu, 4096);
    }
    const off_t length = lseek(fd, 0, SEEK_END);
    if (length < static_cast<off_t>(kBytes)) {
      failure = "short_dmabuf";
      break;
    }
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC handle = {};
    handle.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD;
    handle.handle.fd = fd;
    handle.size = static_cast<unsigned long long>(length);
    CUexternalMemory ext = nullptr;
    CUresult status = cuImportExternalMemory(&ext, &handle);
    CUdeviceptr mapped = 0;
    if (ok(status)) {
      imports.push_back(ext);
      CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer = {};
      buffer.offset = 0;
      buffer.size = static_cast<unsigned long long>(length);
      status = cuExternalMemoryGetMappedBuffer(&mapped, ext, &buffer);
    }
    if (!ok(status)) {
      failure = name_of(status);
      break;
    }
    objects.push_back(mapped);
    unsigned long long flags = 0;
    const char* access = "unknown";
    if (ok(cuPointerGetAttribute(&flags, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS, mapped))) {
      const unsigned value = static_cast<unsigned>(flags & 0xffffffffULL);
      access = value == CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE ? "READWRITE"
               : value == CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READ    ? "READ"
                                                                    : "NONE";
      if (value == CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE) ++readwrite;
    }
    log_line("nvsci receiver (writer): object " + std::to_string(i) +
             " mmap(PROT_READ|PROT_WRITE, MAP_SHARED) of fd " + std::to_string(fd) + ": " +
             (cpu == MAP_FAILED ? std::string("refused errno ") + std::to_string(cpu_errno) : std::string("allowed")) +
             "; cuImportExternalMemory(CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD, fd " + std::to_string(fd) + ", " +
             std::to_string(static_cast<long long>(length)) + " bytes) ok, cuExternalMemoryGetMappedBuffer(0, " +
             std::to_string(static_cast<long long>(length)) + ") ok, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS " + access);
  }

  const char* delay = std::getenv("STATOR_FAULT_DELAY_MS");
  const long long due = started + (delay != nullptr ? std::atoll(delay) : 0LL) * 1000000LL;
  const long long wait_ns = due - now_ns();
  if (wait_ns > 0) usleep(static_cast<useconds_t>(wait_ns / 1000));
  const long long start = now_ns();
  size_t written = 0;
  bool context_ok = true;
  for (const CUdeviceptr object : objects) {
    if (std::strcmp(failure, "CUDA_SUCCESS") != 0) break;
    const cudaError_t status = zero(reinterpret_cast<void*>(object));
    if (status != cudaSuccess) {
      failure = cudaGetErrorName(status);
      context_ok = false;
      break;
    }
    ++written;
  }
  std::printf("WRITE route=nvsciipc start_ns=%lld end_ns=%lld targets=%zu written=%zu result=%s endpoint=%s "
              "ipc_readonly=%zu own_fd_rdonly=%zu cpu_write_refused=%zu gpu_readwrite=%zu\n",
              start, now_ns(), received.fds.size(), written, failure, endpoint, received.readonly,
              received.rdonly_fds, cpu_refused, readwrite);
  std::fflush(stdout);

  if (context_ok) {
    for (const CUdeviceptr object : objects) cuMemFree(object);
    for (const CUexternalMemory ext : imports) cuDestroyExternalMemory(ext);
  }
  const size_t freed = received.objects.size();
  const bool endpoint_open = received.channel.opened;
  nvsci_share::release(received);
  NvSciBufModuleClose(module);
  NvSciIpcDeinit();
  log_line("nvsci receiver (writer): freed " + std::to_string(freed) + " NvSciBuf objects after their CUDA mappings" +
           (context_ok ? "" : " (CUDA context in error, mappings left to the exit)") + ", closed " +
           std::to_string(endpoint_open ? 1 : 0) + " endpoint, the NvSciBuf module and NvSciIpc");
  _exit(0);
}

}

int main() {
  const long long started = now_ns();

  std::vector<int> dmabufs;
  const std::string at_start = nvsci_share::census_text(nvsci_share::fd_census(&dmabufs));
  std::string numbers;
  for (const int fd : nvsci_share::open_fds()) numbers += (numbers.empty() ? "" : ",") + std::to_string(fd);
  log_line("nvsci receiver (writer): descriptors at the start of the process, before CUDA: " + at_start + " (dma-buf: " +
           std::to_string(dmabufs.size()) + "; fds " + numbers + ")");
  CUdevice device = 0;
  CUcontext context = nullptr;
  if (!ok(cuInit(0U)) || !ok(cuDeviceGet(&device, 0)) ||
      !ok(cuDevicePrimaryCtxRetain(&context, device)) ||
      !ok(cuCtxSetCurrent(context)) || cudaSetDevice(0) != cudaSuccess) {
    std::fprintf(stderr, "fault_writer_nvscibuf: no CUDA context\n");
    return 3;
  }
  const char* mode = std::getenv("STATOR_KV_NVSCI");
  const char* endpoint = std::getenv("STATOR_KV_NVSCI_ENDPOINT");
  if (mode != nullptr && mode[0] == '1' && endpoint != nullptr && endpoint[0] != '\0') return nvsci(endpoint, started);
  std::fprintf(stderr, "fault_writer_nvscibuf: needs STATOR_KV_NVSCI=1 and STATOR_KV_NVSCI_ENDPOINT\n");
  return 2;
}
