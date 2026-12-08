#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

__global__ void write_at(char* base, const std::uint64_t* offsets, std::uint64_t count) {
  const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) *reinterpret_cast<std::uint32_t*>(base + offsets[i]) = 0xdeadbeefU;
}

void cpu_touch(const void* data, std::uint64_t bytes) {
  const volatile char* view = static_cast<const volatile char*>(data);
  for (std::uint64_t offset = 0; offset < bytes; offset += 4096) (void)view[offset];
}

int write_blocks(const char* path, const std::string& how) {
  const bool shared = how == "shared";
  const bool copy = how == "copy";
  if (!shared && !copy && how != "readonly" && how != "private") return 2;
  const int fd = open(path, shared ? O_RDWR : O_RDONLY);
  struct stat info {};
  if (fd < 0 || fstat(fd, &info) != 0 || info.st_size <= 0) return 3;
  const auto bytes = static_cast<std::uint64_t>(info.st_size);

  std::vector<std::uint64_t> offsets;
  for (std::uint64_t offset = 0; offset + 4 <= bytes; offset += 2u << 20) {
    const off_t data = lseek(fd, static_cast<off_t>(offset), SEEK_DATA);
    if (data == static_cast<off_t>(offset)) offsets.push_back(offset);
  }
  std::vector<std::uint32_t> before(offsets.size());
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    if (pread(fd, &before[i], 4, static_cast<off_t>(offsets[i])) != 4) return 3;
  }

  char* view = nullptr;
  if (copy) {
    std::vector<char> host(bytes);
    for (std::uint64_t done = 0; done < bytes;) {
      const ssize_t got = pread(fd, host.data() + done, bytes - done, static_cast<off_t>(done));
      if (got <= 0) return 3;
      done += static_cast<std::uint64_t>(got);
    }
    if (cudaMalloc(&view, bytes) != cudaSuccess ||
        cudaMemcpy(view, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      return 3;
    }
  } else {
    const bool writable = shared || how == "private";
    void* mapped = mmap(nullptr, bytes, writable ? PROT_READ | PROT_WRITE : PROT_READ,
                        shared ? MAP_SHARED : MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) return 3;
    view = static_cast<char*>(mapped);
    for (const std::uint64_t offset : offsets) cpu_touch(view + offset, 4096);
  }

  std::uint64_t* list = nullptr;
  if (cudaMalloc(&list, offsets.size() * sizeof(std::uint64_t)) != cudaSuccess ||
      cudaMemcpy(list, offsets.data(), offsets.size() * sizeof(std::uint64_t),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    return 3;
  }
  const auto count = static_cast<std::uint64_t>(offsets.size());
  write_at<<<static_cast<unsigned>((count + 255) / 256), 256>>>(view, list, count);
  const cudaError_t launched = cudaGetLastError();
  const cudaError_t done = cudaDeviceSynchronize();

  std::size_t changed = 0;
  std::size_t own = 0;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    std::uint32_t now = 0;
    if (pread(fd, &now, 4, static_cast<off_t>(offsets[i])) != 4) return 3;
    if (now != before[i]) ++changed;
    std::uint32_t mine = before[i];
    if (copy) {
      if (done == cudaSuccess &&
          cudaMemcpy(&mine, view + offsets[i], 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 3;
      }
    } else {
      std::memcpy(&mine, view + offsets[i], 4);
    }
    if (mine != before[i]) ++own;
  }
  std::printf("WRITER mapping=%s blocks=%llu gpu_write=%s blocks_changed=%zu own_blocks_changed=%zu\n",
              how.c_str(), static_cast<unsigned long long>(count),
              cudaGetErrorName(launched != cudaSuccess ? launched : done), changed, own);
  return 0;
}

}

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "write") return write_blocks(argv[2], argv[3]);
  std::fprintf(stderr, "usage: %s write FILE {shared|readonly|private|copy}\n", argv[0]);
  return 2;
}
