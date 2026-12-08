#include <cuda.h>
#include <cuda_runtime.h>

#include <nvscibuf.h>
#include <nvscierror.h>
#include <nvsciipc.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <setjmp.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
double ms_since(Clock::time_point a) { return ms_between(a, Clock::now()); }

std::string g_case = "unnamed";
const char* g_role = "exporter";

void result(const char* fmt, ...) {
  char body[3072];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(body, sizeof body, fmt, ap);
  va_end(ap);
  char line[3300];
  int n = std::snprintf(line, sizeof line, "RESULT case=%s role=%s %s\n",
                        g_case.c_str(), g_role, body);
  if (n > 0) {
    size_t len = std::min(static_cast<size_t>(n), sizeof line - 1);
    ssize_t w = write(1, line, len);
    (void)w;
  }
}

[[noreturn]] void fatal(const char* stage, const std::string& detail) {
  result("fatal=1 stage=%s detail=%s", stage, detail.c_str());
  std::exit(2);
}

const char* sci_name(NvSciError e) {
  switch (e) {
    case NvSciError_Success: return "Success";
    case NvSciError_Unknown: return "Unknown";
    case NvSciError_NotImplemented: return "NotImplemented";
    case NvSciError_NotSupported: return "NotSupported";
    case NvSciError_AccessDenied: return "AccessDenied";
    case NvSciError_NotPermitted: return "NotPermitted";
    case NvSciError_InvalidState: return "InvalidState";
    case NvSciError_InvalidOperation: return "InvalidOperation";
    case NvSciError_NotInitialized: return "NotInitialized";
    case NvSciError_AlreadyInUse: return "AlreadyInUse";
    case NvSciError_InsufficientMemory: return "InsufficientMemory";
    case NvSciError_InsufficientResource: return "InsufficientResource";
    case NvSciError_ResourceError: return "ResourceError";
    case NvSciError_BadParameter: return "BadParameter";
    case NvSciError_BadAddress: return "BadAddress";
    case NvSciError_Overflow: return "Overflow";
    case NvSciError_Timeout: return "Timeout";
    case NvSciError_TryItAgain: return "TryItAgain";
    case NvSciError_Busy: return "Busy";
    case NvSciError_NoSuchDevice: return "NoSuchDevice";
    case NvSciError_NoSuchEntry: return "NoSuchEntry";
    case NvSciError_ConnectionReset: return "ConnectionReset";
    case NvSciError_ReconciliationFailed: return "ReconciliationFailed";
    case NvSciError_AttrListValidationFailed: return "AttrListValidationFailed";
    case NvSciError_ObjValidationFailed: return "ObjValidationFailed";
    default: return "Other";
  }
}

std::string sci_str(NvSciError e) {
  char b[64];
  std::snprintf(b, sizeof b, "%s(0x%x)", sci_name(e), static_cast<unsigned>(e));
  return b;
}

std::string cuda_str(cudaError_t e) {
  char b[96];
  std::snprintf(b, sizeof b, "%s(%d)", cudaGetErrorName(e), static_cast<int>(e));
  return b;
}

std::string cu_str(CUresult r) {
  const char* name = nullptr;
  cuGetErrorName(r, &name);
  char b[96];
  std::snprintf(b, sizeof b, "%s(%d)", name != nullptr ? name : "?",
                static_cast<int>(r));
  return b;
}

void sci_check(NvSciError e, const char* stage) {
  if (e != NvSciError_Success) fatal(stage, sci_str(e));
}
void cuda_check(cudaError_t e, const char* stage) {
  if (e != cudaSuccess) fatal(stage, cuda_str(e));
}

const char* perm_name(NvSciBufAttrValAccessPerm p) {
  switch (p) {
    case NvSciBufAccessPerm_Readonly: return "Readonly";
    case NvSciBufAccessPerm_ReadWrite: return "ReadWrite";
    case NvSciBufAccessPerm_Auto: return "Auto";
    default: return "Invalid";
  }
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t m = v.size() / 2;
  return (v.size() % 2 != 0U) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

__host__ __device__ inline uint32_t pattern(uint32_t obj, uint64_t w, uint32_t salt) {
  uint32_t x = (obj * 0x9E3779B1u) ^ (static_cast<uint32_t>(w) * 0x85EBCA77u) ^
               (static_cast<uint32_t>(w >> 32) * 0xC2B2AE3Du) ^ salt;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline uint32_t salt_of(uint32_t epoch) { return 0x51A70000u + epoch * 0x01000193u; }

constexpr uint32_t kMarkRo = 0x0BADC0DEu;
constexpr uint32_t kMarkMemcpy = 0x0BADC0DFu;
constexpr uint32_t kMarkDmabuf = 0x0BADD3ADu;
constexpr uint32_t kMarkCtl = 0x600DF00Du;
constexpr uint32_t kMarkCpu = 0xC0FFEE01u;
constexpr uint32_t kMarkDmaCpu = 0xC0FFEE02u;
constexpr uint32_t kTargetCtl = 0xFFFFFFFFu;

__global__ void k_fill(uint32_t* const* ptrs, uint64_t begin, uint64_t end, uint32_t salt) {
  const uint32_t o = blockIdx.y;
  uint32_t* p = ptrs[o];
  for (uint64_t w = begin + blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
       w < end; w += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    p[w] = pattern(o, w, salt);
  }
}

__global__ void k_verify(uint32_t* const* ptrs, uint64_t begin, uint64_t end, uint32_t salt,
                         uint32_t alt, unsigned long long* counts) {
  const uint32_t o = blockIdx.y;
  const uint32_t* p = ptrs[o];
  unsigned long long good = 0, other_epoch = 0, bad = 0;
  for (uint64_t w = begin + blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
       w < end; w += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
    const uint32_t v = p[w];
    if (v == pattern(o, w, salt)) {
      ++good;
    } else if (v == pattern(o, w, alt)) {
      ++other_epoch;
    } else {
      ++bad;
    }
  }
  if (good != 0U) atomicAdd(&counts[0], good);
  if (other_epoch != 0U) atomicAdd(&counts[1], other_epoch);
  if (bad != 0U) atomicAdd(&counts[2], bad);
}

__global__ void k_write_word(uint32_t* p, uint64_t w, uint32_t v) {
  *reinterpret_cast<volatile uint32_t*>(p + w) = v;
}

dim3 grid_for(uint64_t words, size_t nobj) {
  uint64_t gx = (words + 256ULL * 32ULL - 1ULL) / (256ULL * 32ULL);
  gx = std::max<uint64_t>(1, std::min<uint64_t>(gx, 1024));
  return dim3(static_cast<unsigned>(gx), static_cast<unsigned>(nobj), 1);
}

enum MsgType : uint32_t {
  M_CONFIG = 1,
  M_HELLO,
  M_REQ_ATTR,
  M_ATTR,
  M_OBJS,
  M_MAPPED,
  M_VERIFIED,
  M_RELEASE,
  M_RELEASED,
  M_UPDATE_REQ,
  M_UPDATED,
  M_CHECK_WORD,
  M_CHECKED,
  M_BYE,
};

constexpr uint32_t kMagic = 0x4E564250u;

struct MsgHdr {
  uint32_t magic;
  uint32_t type;
  uint64_t len;
};

struct Ipc {
  NvSciIpcEndpoint h = 0;
  int fd = -1;
  uint32_t fs = 0;
  uint32_t nframes = 0;
  std::vector<uint8_t> frame;
  long select_timeouts = 0;
  double timeout_s = 120.0;
  pid_t peer = -1;
  Clock::time_point last_first_frame;

  bool open(const char* name) {
    NvSciError e = NvSciIpcOpenEndpoint(name, &h);
    if (e != NvSciError_Success) {
      result("stage=ipc_open endpoint=%s err=%s", name, sci_str(e).c_str());
      return false;
    }
    NvSciIpcEndpointInfo info{};
    sci_check(NvSciIpcGetEndpointInfo(h, &info), "ipc_info");
    fs = info.frame_size;
    nframes = info.nframes;
    frame.assign(fs, 0);
    int32_t efd = -1;
    sci_check(NvSciIpcGetLinuxEventFd(h, &efd), "ipc_event_fd");
    fd = efd;
    sci_check(NvSciIpcResetEndpointSafe(h), "ipc_reset");
    return true;
  }

  bool wait_events(uint32_t mask, double seconds) {
    const Clock::time_point start = Clock::now();
    for (;;) {
      uint32_t ev = 0;
      NvSciError e = NvSciIpcGetEventSafe(h, &ev);
      if (e != NvSciError_Success) fatal("ipc_get_event", sci_str(e));
      if ((ev & mask) != 0U) return true;
      if (ms_since(start) > seconds * 1000.0) return false;
      if (peer > 0) {
        int st = 0;
        if (waitpid(peer, &st, WNOHANG) == peer) {
          peer = -1;
          fatal("peer_exited", WIFEXITED(st) ? "code:" + std::to_string(WEXITSTATUS(st))
                                             : "signal:" + std::to_string(WTERMSIG(st)));
        }
      }
      fd_set rf;
      FD_ZERO(&rf);
      FD_SET(fd, &rf);
      timeval tv{0, 5000};
      int r = select(fd + 1, &rf, nullptr, nullptr, &tv);
      if (r == 0) ++select_timeouts;
    }
  }

  bool connect(double seconds) {
    return wait_events(NV_SCI_IPC_EVENT_CONN_EST_ALL, seconds);
  }

  void write_frame(const void* p, size_t n) {
    std::memset(frame.data(), 0, fs);
    std::memcpy(frame.data(), p, n);
    for (;;) {
      uint32_t bytes = 0;
      NvSciError e = NvSciIpcWriteSafe(h, frame.data(), fs, &bytes);
      if (e == NvSciError_Success) return;
      if (e != NvSciError_InsufficientMemory) fatal("ipc_write", sci_str(e));
      if (!wait_events(NV_SCI_IPC_EVENT_WRITE, timeout_s)) fatal("ipc_write", "timeout");
    }
  }

  void read_frame() {
    for (;;) {
      uint32_t bytes = 0;
      NvSciError e = NvSciIpcReadSafe(h, frame.data(), fs, &bytes);
      if (e == NvSciError_Success) return;
      if (e != NvSciError_InsufficientMemory) fatal("ipc_read", sci_str(e));
      if (!wait_events(NV_SCI_IPC_EVENT_READ, timeout_s)) fatal("ipc_read", "timeout");
    }
  }

  void send(uint32_t type, const void* data, size_t len) {
    MsgHdr hdr{kMagic, type, len};
    write_frame(&hdr, sizeof hdr);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t off = 0; off < len; off += fs) write_frame(p + off, std::min<size_t>(fs, len - off));
  }

  template <class T>
  void send_pod(uint32_t type, const T& v) {
    send(type, &v, sizeof v);
  }

  uint32_t recv_any(std::vector<uint8_t>& out) {
    read_frame();
    last_first_frame = Clock::now();
    MsgHdr hdr{};
    std::memcpy(&hdr, frame.data(), sizeof hdr);
    if (hdr.magic != kMagic) fatal("ipc_recv", "bad magic");
    out.resize(hdr.len);
    for (size_t off = 0; off < hdr.len; off += fs) {
      read_frame();
      std::memcpy(out.data() + off, frame.data(), std::min<size_t>(fs, hdr.len - off));
    }
    return hdr.type;
  }

  void recv(uint32_t type, std::vector<uint8_t>& out) {
    uint32_t got = recv_any(out);
    if (got != type) {
      fatal("ipc_recv", "expected type " + std::to_string(type) + " got " + std::to_string(got));
    }
  }

  template <class T>
  T recv_pod(uint32_t type) {
    std::vector<uint8_t> b;
    recv(type, b);
    T v{};
    if (b.size() != sizeof v) fatal("ipc_recv", "size mismatch for type " + std::to_string(type));
    std::memcpy(&v, b.data(), sizeof v);
    return v;
  }
};

struct Writer {
  std::vector<uint8_t> b;
  void put(const void* p, size_t n) {
    const uint8_t* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  }
  template <class T>
  void pod(const T& v) {
    put(&v, sizeof v);
  }
};

struct Reader {
  const uint8_t* p;
  size_t n;
  size_t off = 0;
  const uint8_t* take(size_t k) {
    if (off + k > n) fatal("parse", "short message");
    const uint8_t* r = p + off;
    off += k;
    return r;
  }
  template <class T>
  T pod() {
    T v{};
    std::memcpy(&v, take(sizeof v), sizeof v);
    return v;
  }
};

enum WriteTest : uint32_t { WT_NONE = 0, WT_RO = 1, WT_MEMCPY = 2, WT_DMABUF = 3 };

const char* write_test_name(uint32_t w) {
  switch (w) {
    case WT_RO: return "ro";
    case WT_MEMCPY: return "memcpy";
    case WT_DMABUF: return "dmabuf";
    default: return "none";
  }
}

struct Config {
  uint64_t objs;
  uint64_t size;
  uint32_t reps;
  uint32_t check;
  uint32_t write_test;
  uint32_t escalate;
  uint32_t fill_cpu;
  uint32_t exp_cpu;
  uint32_t imp_cpu;
  uint32_t main_rw;
};

struct Hello {
  int32_t pid;
  int32_t pad;
  char gpu[64];
};

struct ReqAttr {
  int32_t rep;
  uint32_t check;
};

struct ObjsHdr {
  int32_t rep;
  uint32_t check;
  uint64_t n;
  uint64_t len_recon;
  uint64_t len_recon_ctl;
  uint32_t has_ctl;
  uint32_t n_extra;
};

struct Mapped {
  double recv_ms;
  double imp_attr_ms;
  double imp_obj_ms;
  double cuda_import_ms;
  double cuda_map_ms;
  int32_t map_err;
  uint32_t mapped_objs;
};

struct Verified {
  uint64_t good;
  uint64_t other_epoch;
  uint64_t bad;
  double verify_ms;
};

struct Released {
  double release_ms;
};

struct Updated {
  double update_ms;
};

struct CheckWord {
  uint32_t target;
  uint32_t marker;
  uint64_t word;
  uint32_t expect_old;
  uint32_t pad;
  char what[48];
};

struct Checked {
  uint32_t gpu_val;
  uint32_t cpu_val;
  int32_t gpu_status;
  int32_t cpu_status;
};

NvSciRmGpuId gpu_id_of_device(int dev) {
  CUdevice d = 0;
  CUuuid uuid{};
  if (cuDeviceGet(&d, dev) != CUDA_SUCCESS || cuDeviceGetUuid(&uuid, d) != CUDA_SUCCESS) {
    fatal("gpu_uuid", "cuDeviceGetUuid failed");
  }
  NvSciRmGpuId id{};
  static_assert(sizeof id.bytes == sizeof uuid.bytes, "uuid size");
  std::memcpy(id.bytes, uuid.bytes, sizeof id.bytes);
  return id;
}

std::string uuid_text(const NvSciRmGpuId& id) {
  char b[64];
  char* p = b;
  for (int i = 0; i < 16; ++i) p += std::snprintf(p, 4, "%02x", id.bytes[i]);
  return b;
}

NvSciBufAttrList make_list(NvSciBufModule mod, uint64_t size, NvSciBufAttrValAccessPerm perm,
                           bool cpu, const NvSciRmGpuId& gpu) {
  NvSciBufAttrList l = nullptr;
  sci_check(NvSciBufAttrListCreate(mod, &l), "attr_create");
  NvSciBufType type = NvSciBufType_RawBuffer;
  bool need_cpu = cpu;
  NvSciBufAttrKeyValuePair kv[] = {
      {NvSciBufGeneralAttrKey_Types, &type, sizeof type},
      {NvSciBufRawBufferAttrKey_Size, &size, sizeof size},
      {NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof perm},
      {NvSciBufGeneralAttrKey_NeedCpuAccess, &need_cpu, sizeof need_cpu},
      {NvSciBufGeneralAttrKey_GpuId, &gpu, sizeof gpu},
  };
  sci_check(NvSciBufAttrListSetAttrs(l, kv, sizeof kv / sizeof kv[0]), "attr_set");
  return l;
}

bool get_attr(NvSciBufAttrList l, NvSciBufAttrKey key, const void** value, size_t* len) {
  NvSciBufAttrKeyValuePair kv{key, nullptr, 0};
  NvSciError e = NvSciBufAttrListGetAttrs(l, &kv, 1);
  if (e != NvSciError_Success || kv.value == nullptr || kv.len == 0) return false;
  *value = kv.value;
  *len = kv.len;
  return true;
}

std::string perm_of_list(NvSciBufAttrList l) {
  const void* v = nullptr;
  size_t len = 0;
  if (!get_attr(l, NvSciBufGeneralAttrKey_ActualPerm, &v, &len) || len < sizeof(NvSciBufAttrValAccessPerm)) {
    return "na";
  }
  return perm_name(*static_cast<const NvSciBufAttrValAccessPerm*>(v));
}

std::string perm_of_obj(NvSciBufObj o) {
  NvSciBufAttrList l = nullptr;
  if (NvSciBufObjGetAttrList(o, &l) != NvSciError_Success) return "na";
  return perm_of_list(l);
}

uint64_t size_of_list(NvSciBufAttrList l) {
  const void* v = nullptr;
  size_t len = 0;
  if (!get_attr(l, NvSciBufRawBufferAttrKey_Size, &v, &len) || len < sizeof(uint64_t)) return 0;
  return *static_cast<const uint64_t*>(v);
}

std::string bool_attr(NvSciBufAttrList l, NvSciBufAttrKey key) {
  const void* v = nullptr;
  size_t len = 0;
  if (!get_attr(l, key, &v, &len) || len < sizeof(bool)) return "na";
  return *static_cast<const bool*>(v) ? "1" : "0";
}

std::string gpu_cache_attr(NvSciBufAttrList l, NvSciBufAttrKey key) {
  const void* v = nullptr;
  size_t len = 0;
  if (!get_attr(l, key, &v, &len) || len < sizeof(NvSciBufAttrValGpuCache)) return "na";
  const NvSciBufAttrValGpuCache* c = static_cast<const NvSciBufAttrValGpuCache*>(v);
  std::string s;
  for (size_t i = 0; i < len / sizeof(NvSciBufAttrValGpuCache); ++i) {
    if (!s.empty()) s += ",";
    s += c[i].cacheability ? "1" : "0";
  }
  return s;
}

std::string attr_summary(NvSciBufAttrList l) {
  const void* v = nullptr;
  size_t len = 0;
  std::string align = "na";
  if (get_attr(l, NvSciBufRawBufferAttrKey_Align, &v, &len) && len >= sizeof(uint64_t)) {
    align = std::to_string(*static_cast<const uint64_t*>(v));
  }
  char b[512];
  std::snprintf(b, sizeof b,
                "actual_perm=%s size=%llu align=%s need_cpu=%s cpu_cache=%s cpu_sw_coherency=%s "
                "gpu_cache=%s gpu_sw_coherency=%s",
                perm_of_list(l).c_str(), static_cast<unsigned long long>(size_of_list(l)),
                align.c_str(), bool_attr(l, NvSciBufGeneralAttrKey_NeedCpuAccess).c_str(),
                bool_attr(l, NvSciBufGeneralAttrKey_EnableCpuCache).c_str(),
                bool_attr(l, NvSciBufGeneralAttrKey_CpuNeedSwCacheCoherency).c_str(),
                gpu_cache_attr(l, NvSciBufGeneralAttrKey_EnableGpuCache).c_str(),
                gpu_cache_attr(l, NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency).c_str());
  return b;
}

std::vector<uint8_t> export_unreconciled(NvSciBufAttrList l, NvSciIpcEndpoint ep) {
  void* desc = nullptr;
  size_t len = 0;
  sci_check(NvSciBufAttrListIpcExportUnreconciled(&l, 1, ep, &desc, &len), "attr_export_unreconciled");
  std::vector<uint8_t> out(static_cast<uint8_t*>(desc), static_cast<uint8_t*>(desc) + len);
  NvSciBufAttrListFreeDesc(desc);
  return out;
}

struct CudaMap {
  cudaExternalMemory_t ext = nullptr;
  uint32_t* ptr = nullptr;
};

cudaError_t cuda_import(NvSciBufObj o, uint64_t size, CudaMap* m) {
  cudaExternalMemoryHandleDesc d{};
  d.type = cudaExternalMemoryHandleTypeNvSciBuf;
  d.handle.nvSciBufObject = o;
  d.size = size;
  return cudaImportExternalMemory(&m->ext, &d);
}

cudaError_t cuda_map(uint64_t size, CudaMap* m) {
  cudaExternalMemoryBufferDesc b{};
  b.offset = 0;
  b.size = size;
  b.flags = 0;
  void* p = nullptr;
  cudaError_t e = cudaExternalMemoryGetMappedBuffer(&p, m->ext, &b);
  m->ptr = static_cast<uint32_t*>(p);
  return e;
}

void cuda_unmap(CudaMap* m) {
  if (m->ptr != nullptr) cudaFree(m->ptr);
  if (m->ext != nullptr) cudaDestroyExternalMemory(m->ext);
  m->ptr = nullptr;
  m->ext = nullptr;
}

std::string access_flags(const void* p) {
  unsigned long long flags = 0;
  CUresult r = cuPointerGetAttribute(&flags, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS,
                                     reinterpret_cast<CUdeviceptr>(p));
  if (r != CUDA_SUCCESS) return "err:" + cu_str(r);
  switch (static_cast<unsigned>(flags & 0xffffffffULL)) {
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAG_NONE: return "NONE";
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READ: return "READ";
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE: return "READWRITE";
    default: return "value:" + std::to_string(flags);
  }
}

void start_cuda() {
  cuda_check(cudaSetDevice(0), "cuda_set_device");
  cuda_check(cudaFree(nullptr), "cuda_init");
}

struct Counts {
  unsigned long long good = 0, other_epoch = 0, bad = 0;
  cudaError_t err = cudaSuccess;
  double ms = 0.0;
};

Counts gpu_verify(uint32_t* const* dptrs, size_t nobj, uint64_t begin, uint64_t end, uint32_t salt,
                  uint32_t alt, unsigned long long* dcounts) {
  Counts c;
  Clock::time_point t = Clock::now();
  cudaMemset(dcounts, 0, 3 * sizeof(unsigned long long));
  k_verify<<<grid_for(end - begin, nobj), 256>>>(dptrs, begin, end, salt, alt, dcounts);
  c.err = cudaGetLastError();
  if (c.err == cudaSuccess) c.err = cudaDeviceSynchronize();
  unsigned long long h[3] = {0, 0, 0};
  if (c.err == cudaSuccess) c.err = cudaMemcpy(h, dcounts, sizeof h, cudaMemcpyDeviceToHost);
  c.good = h[0];
  c.other_epoch = h[1];
  c.bad = h[2];
  c.ms = ms_since(t);
  return c;
}

uint32_t** upload_ptrs(const std::vector<uint32_t*>& ptrs) {
  uint32_t** d = nullptr;
  cuda_check(cudaMalloc(&d, ptrs.size() * sizeof(uint32_t*)), "cuda_malloc_ptrs");
  cuda_check(cudaMemcpy(d, ptrs.data(), ptrs.size() * sizeof(uint32_t*), cudaMemcpyHostToDevice),
             "cuda_copy_ptrs");
  return d;
}

sigjmp_buf g_jmp;
volatile sig_atomic_t g_signal = 0;

void on_fault(int s) {
  g_signal = s;
  siglongjmp(g_jmp, 1);
}

int guarded_store(volatile uint32_t* p, uint32_t v) {
  struct sigaction sa {};
  struct sigaction old_segv {};
  struct sigaction old_bus {};
  sa.sa_handler = on_fault;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGSEGV, &sa, &old_segv);
  sigaction(SIGBUS, &sa, &old_bus);
  int r = 0;
  g_signal = 0;
  if (sigsetjmp(g_jmp, 1) == 0) {
    *p = v;
    r = 0;
  } else {
    r = g_signal;
  }
  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  return r;
}

std::string maps_entry(const void* p) {
  FILE* f = std::fopen("/proc/self/maps", "r");
  if (f == nullptr) return "na";
  char line[1024];
  std::string out = "not_found";
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  while (std::fgets(line, sizeof line, f) != nullptr) {
    unsigned long s = 0, e = 0;
    char perms[8] = {0};
    if (std::sscanf(line, "%lx-%lx %7s", &s, &e, perms) == 3 && a >= s && a < e) {
      std::string l(line);
      while (!l.empty() && (l.back() == '\n' || l.back() == ' ')) l.pop_back();
      std::string path = "none";
      int field = 0;
      size_t i = 0;
      while (i < l.size() && field < 5) {
        while (i < l.size() && l[i] != ' ') ++i;
        while (i < l.size() && l[i] == ' ') ++i;
        ++field;
      }
      if (i < l.size()) path = l.substr(i);
      for (char& c : path) {
        if (c == ' ') c = '_';
      }
      out = std::string(perms) + ",path=" + path;
      break;
    }
  }
  std::fclose(f);
  return out;
}

const char* accmode(int fd) {
  int fl = fcntl(fd, F_GETFL);
  if (fl < 0) return "err";
  switch (fl & O_ACCMODE) {
    case O_RDONLY: return "O_RDONLY";
    case O_WRONLY: return "O_WRONLY";
    case O_RDWR: return "O_RDWR";
    default: return "other";
  }
}

struct ImpObj {
  NvSciBufObj obj = nullptr;
  CudaMap map;
};

struct Importer {
  Ipc ipc;
  NvSciBufModule mod = nullptr;
  NvSciRmGpuId gpu{};
  Config cfg{};
  unsigned long long* dcounts = nullptr;

  Checked ask_exporter(uint32_t target, uint64_t word, uint32_t marker, uint32_t expect_old,
                       const char* what) {
    CheckWord c{};
    c.target = target;
    c.word = word;
    c.marker = marker;
    c.expect_old = expect_old;
    std::snprintf(c.what, sizeof c.what, "%s", what);
    ipc.send_pod(M_CHECK_WORD, c);
    return ipc.recv_pod<Checked>(M_CHECKED);
  }

  static std::string seen_text(const Checked& k, uint32_t marker) {
    char b[192];
    std::snprintf(b, sizeof b, "exporter_gpu_val=0x%08x exporter_sees_gpu=%s exporter_cpu=%s",
                  k.gpu_val, k.gpu_status != 0 ? "err" : (k.gpu_val == marker ? "yes" : "no"),
                  k.cpu_status == -1 ? "na" : (k.cpu_status != 0 ? "err" : (k.cpu_val == marker ? "yes" : "no")));
    return b;
  }

  void run() {
    sci_check(NvSciBufModuleOpen(&mod), "buf_module_open");
    start_cuda();
    gpu = gpu_id_of_device(0);
    cuda_check(cudaMalloc(&dcounts, 3 * sizeof(unsigned long long)), "cuda_malloc_counts");
    Hello h{};
    h.pid = getpid();
    std::snprintf(h.gpu, sizeof h.gpu, "%s", uuid_text(gpu).c_str());
    cfg = ipc.recv_pod<Config>(M_CONFIG);
    ipc.send_pod(M_HELLO, h);
    for (;;) {
      std::vector<uint8_t> b;
      uint32_t type = ipc.recv_any(b);
      if (type == M_BYE) return;
      if (type != M_REQ_ATTR || b.size() != sizeof(ReqAttr)) fatal("importer_loop", "unexpected message");
      ReqAttr req{};
      std::memcpy(&req, b.data(), sizeof req);
      if (one_rep(req)) return;
    }
  }

  bool one_rep(const ReqAttr& req) {
    const bool check = req.check != 0U;
    const NvSciBufAttrValAccessPerm main_perm = cfg.main_rw != 0U ? NvSciBufAccessPerm_ReadWrite : NvSciBufAccessPerm_Readonly;
    NvSciBufAttrList ro = make_list(mod, cfg.size, main_perm, cfg.imp_cpu != 0U, gpu);
    NvSciBufAttrList rw = nullptr;
    Writer w;
    uint32_t count = check ? 2 : 1;
    w.pod(count);
    std::vector<uint8_t> d0 = export_unreconciled(ro, ipc.h);
    w.pod(static_cast<uint64_t>(d0.size()));
    w.put(d0.data(), d0.size());
    if (check) {
      rw = make_list(mod, cfg.size, NvSciBufAccessPerm_ReadWrite, cfg.imp_cpu != 0U, gpu);
      std::vector<uint8_t> d1 = export_unreconciled(rw, ipc.h);
      w.pod(static_cast<uint64_t>(d1.size()));
      w.put(d1.data(), d1.size());
    }
    ipc.send(M_ATTR, w.b.data(), w.b.size());

    std::vector<uint8_t> msg;
    ipc.recv(M_OBJS, msg);
    Mapped t{};
    t.recv_ms = ms_since(ipc.last_first_frame);
    Reader r{msg.data(), msg.size()};
    ObjsHdr oh = r.pod<ObjsHdr>();
    const uint8_t* recon_desc = r.take(oh.len_recon);
    const uint8_t* recon_ctl_desc = oh.len_recon_ctl != 0U ? r.take(oh.len_recon_ctl) : nullptr;
    std::vector<NvSciBufObjIpcExportDescriptor> descs(oh.n);
    for (auto& d : descs) d = r.pod<NvSciBufObjIpcExportDescriptor>();
    NvSciBufObjIpcExportDescriptor ctl_desc{};
    if (oh.has_ctl != 0U) ctl_desc = r.pod<NvSciBufObjIpcExportDescriptor>();
    std::vector<NvSciBufObjIpcExportDescriptor> extra(oh.n_extra);
    for (auto& d : extra) d = r.pod<NvSciBufObjIpcExportDescriptor>();

    Clock::time_point t0 = Clock::now();
    NvSciBufAttrList recon = nullptr;
    sci_check(NvSciBufAttrListIpcImportReconciled(mod, ipc.h, recon_desc, oh.len_recon, &ro, 1, &recon),
              "attr_import_reconciled");
    t.imp_attr_ms = ms_since(t0);
    const uint64_t size = size_of_list(recon);
    if (size == 0) fatal("attr_import_reconciled", "no size");

    std::vector<ImpObj> objs(oh.n);
    t0 = Clock::now();
    for (size_t i = 0; i < oh.n; ++i) {
      NvSciError e = NvSciBufObjIpcImport(ipc.h, &descs[i], recon, main_perm, 0, &objs[i].obj);
      if (e != NvSciError_Success) fatal("obj_import", "object " + std::to_string(i) + " " + sci_str(e));
    }
    t.imp_obj_ms = ms_since(t0);
    t0 = Clock::now();
    for (size_t i = 0; i < oh.n; ++i) {
      cudaError_t e = cuda_import(objs[i].obj, size, &objs[i].map);
      if (e != cudaSuccess) fatal("cuda_import", "object " + std::to_string(i) + " " + cuda_str(e));
    }
    t.cuda_import_ms = ms_since(t0);
    t0 = Clock::now();
    for (size_t i = 0; i < oh.n; ++i) {
      cudaError_t e = cuda_map(size, &objs[i].map);
      if (e != cudaSuccess) {
        if (t.map_err == 0) t.map_err = static_cast<int32_t>(e);
        objs[i].map.ptr = nullptr;
        cudaGetLastError();
      } else {
        ++t.mapped_objs;
      }
    }
    t.cuda_map_ms = ms_since(t0);
    ipc.send_pod(M_MAPPED, t);

    std::vector<uint32_t*> ptrs(oh.n);
    for (size_t i = 0; i < oh.n; ++i) ptrs[i] = objs[i].map.ptr;
    uint32_t** dptrs = upload_ptrs(ptrs);
    const uint64_t words = size / 4;

    if (!check) {
      Verified v{0, 0, 0, 0.0};
      if (t.map_err == 0) {
        Counts c = gpu_verify(dptrs, oh.n, 0, words, salt_of(1), salt_of(0), dcounts);
        if (c.err != cudaSuccess) fatal("verify", cuda_str(c.err));
        v = Verified{c.good, c.other_epoch, c.bad, c.ms};
      }
      ipc.send_pod(M_VERIFIED, v);
      ipc.recv_pod<ReqAttr>(M_RELEASE);
      Clock::time_point tr = Clock::now();
      cudaFree(dptrs);
      for (auto& o : objs) {
        cuda_unmap(&o.map);
        NvSciBufObjFree(o.obj);
      }
      NvSciBufAttrListFree(recon);
      NvSciBufAttrListFree(ro);
      Released rel{ms_since(tr)};
      ipc.send_pod(M_RELEASED, rel);
      return false;
    }

    check_rep(objs, dptrs, recon, size, words, rw, recon_ctl_desc, oh, ctl_desc, extra);
    return true;
  }

  void check_rep(std::vector<ImpObj>& objs, uint32_t** dptrs, NvSciBufAttrList recon, uint64_t size,
                 uint64_t words, NvSciBufAttrList rw, const uint8_t* recon_ctl_desc, const ObjsHdr& oh,
                 const NvSciBufObjIpcExportDescriptor& ctl_desc,
                 std::vector<NvSciBufObjIpcExportDescriptor>& extra) {
    const uint64_t half = words / 2;
    const size_t n = objs.size();
    result("check=attrs list=imported_reconciled %s", attr_summary(recon).c_str());
    std::string gpu_path = "nvscibuf";
    if (objs[0].map.ptr == nullptr) {

      CUdeviceptr dp = 0;
      CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd{};
      bd.offset = 0;
      bd.size = size;
      CUresult rr = cuExternalMemoryGetMappedBuffer(&dp, reinterpret_cast<CUexternalMemory>(objs[0].map.ext), &bd);
      CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd2{};
      bd2.offset = 0;
      bd2.size = 64ULL << 10;
      CUdeviceptr dp2 = 0;
      CUresult rr2 = cuExternalMemoryGetMappedBuffer(&dp2, reinterpret_cast<CUexternalMemory>(objs[0].map.ext), &bd2);
      result("check=nvscibuf_cuda_map obj_perm=%s cuda_import=ok map_full=%s map_64k=%s", perm_of_obj(objs[0].obj).c_str(),
             cu_str(rr).c_str(), cu_str(rr2).c_str());
      cudaGetLastError();
      std::vector<uint32_t*> fb(n, nullptr);
      std::string err = "none";
      double fd_ms = 0.0, imp_ms = 0.0, map_ms = 0.0;
      for (size_t i = 0; i < n && err == "none"; ++i) {
        Clock::time_point tf = Clock::now();
        int fd = -1;
        NvSciError e = NvSciBufObjGetDmaBufFd(objs[i].obj, &fd);
        if (e != NvSciError_Success) { err = "get_fd:" + sci_str(e); break; }
        fd_ms += ms_since(tf);
        tf = Clock::now();
        CUexternalMemory ext = nullptr;
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC hd{};
        hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD;
        hd.handle.fd = fd;
        hd.size = size;
        CUresult ri = cuImportExternalMemory(&ext, &hd);
        if (ri != CUDA_SUCCESS) { close(fd); err = "cu_import:" + cu_str(ri); break; }
        imp_ms += ms_since(tf);
        tf = Clock::now();
        CUdeviceptr p = 0;
        CUresult rm = cuExternalMemoryGetMappedBuffer(&p, ext, &bd);
        if (rm != CUDA_SUCCESS) { err = "cu_map:" + cu_str(rm); break; }
        map_ms += ms_since(tf);
        fb[i] = reinterpret_cast<uint32_t*>(p);
      }
      result("check=dmabuf_fallback objs=%zu err=%s cuda_access_flags=%s get_fd_ms=%.3f cu_import_ms=%.3f cu_map_ms=%.3f "
             "total_ms=%.3f per_obj_us=%.2f",
             n, err.c_str(), fb[0] != nullptr ? access_flags(fb[0]).c_str() : "na", fd_ms, imp_ms, map_ms,
             fd_ms + imp_ms + map_ms, 1000.0 * (fd_ms + imp_ms + map_ms) / static_cast<double>(n));
      if (err != "none") {
        result("check=read_initial skipped=no_gpu_mapping");
        ReqAttr bye{0, 0};
        ipc.send_pod(M_BYE, bye);
        ipc.recv_pod<ReqAttr>(M_BYE);
        return;
      }
      for (size_t i = 0; i < n; ++i) objs[i].map.ptr = fb[i];
      cudaMemcpy(dptrs, fb.data(), n * sizeof(uint32_t*), cudaMemcpyHostToDevice);
      gpu_path = "dmabuf_of_readonly_obj";
    }
    result("check=gpu_path path=%s", gpu_path.c_str());
    NvSciBufAttrList l0 = nullptr;
    if (NvSciBufObjGetAttrList(objs[0].obj, &l0) == NvSciError_Success) {
      result("check=attrs list=imported_obj0 %s", attr_summary(l0).c_str());
    }
    result("check=cuda_access_flags target=ro_obj0 flags=%s", access_flags(objs[0].map.ptr).c_str());

    Counts a1 = gpu_verify(dptrs, n, 0, half, salt_of(1), salt_of(0), dcounts);
    Counts a2 = gpu_verify(dptrs, n, half, words, salt_of(0), salt_of(2), dcounts);
    uint32_t ce = 0;
    cudaError_t ce_err = cudaMemcpy(&ce, objs[0].map.ptr, 4, cudaMemcpyDeviceToHost);
    result("check=read_initial objs=%zu words_per_obj=%llu first_half_good=%llu first_half_bad=%llu "
           "second_half_good=%llu second_half_bad=%llu verify_err=%s ce_read_err=%s ce_read_ok=%d gpu_read_ok=%d",
           n, static_cast<unsigned long long>(words), a1.good, a1.other_epoch + a1.bad, a2.good,
           a2.other_epoch + a2.bad, cuda_str(a1.err != cudaSuccess ? a1.err : a2.err).c_str(),
           cuda_str(ce_err).c_str(), ce == pattern(0, 0, salt_of(1)) ? 1 : 0,
           (a1.good == n * half && a2.good == n * (words - half)) ? 1 : 0);

    ReqAttr dummy{0, 0};
    ipc.send_pod(M_UPDATE_REQ, dummy);
    Updated up = ipc.recv_pod<Updated>(M_UPDATED);
    Counts b1 = gpu_verify(dptrs, n, half, words, salt_of(2), salt_of(0), dcounts);
    const unsigned long long total = static_cast<unsigned long long>(n) * (words - half);
    std::string retry = "na";
    if (b1.good != total) {
      usleep(200000);
      Counts b2 = gpu_verify(dptrs, n, half, words, salt_of(2), salt_of(0), dcounts);
      retry = "new=" + std::to_string(b2.good) + ",old=" + std::to_string(b2.other_epoch) +
              ",other=" + std::to_string(b2.bad);
    }
    result("check=update_visible exporter_update_ms=%.3f words=%llu new=%llu old=%llu other=%llu "
           "seen=%s after_200ms=%s err=%s",
           up.update_ms, total, b1.good, b1.other_epoch, b1.bad,
           b1.good == total ? "all" : (b1.good == 0 ? "none" : "partial"), retry.c_str(),
           cuda_str(b1.err).c_str());

    if (cfg.escalate != 0U) escalate(objs, recon, size, words, extra);

    if (oh.has_ctl != 0U && recon_ctl_desc != nullptr) {
      NvSciBufAttrList recon_ctl = nullptr;
      NvSciError e = NvSciBufAttrListIpcImportReconciled(mod, ipc.h, recon_ctl_desc, oh.len_recon_ctl, &rw, 1,
                                                         &recon_ctl);
      NvSciBufObj ctl = nullptr;
      if (e == NvSciError_Success) e = NvSciBufObjIpcImport(ipc.h, &ctl_desc, recon_ctl, NvSciBufAccessPerm_ReadWrite, 0, &ctl);
      if (e != NvSciError_Success) {
        result("check=control_rw_write import_err=%s", sci_str(e).c_str());
      } else {
        CudaMap m;
        cudaError_t ce1 = cuda_import(ctl, size, &m);
        if (ce1 == cudaSuccess) ce1 = cuda_map(size, &m);
        std::string flags = ce1 == cudaSuccess ? access_flags(m.ptr) : "na";
        cudaError_t launch = cudaSuccess, sync = cudaSuccess;
        if (ce1 == cudaSuccess) {
          k_write_word<<<1, 1>>>(m.ptr, 5, kMarkCtl);
          launch = cudaGetLastError();
          sync = cudaDeviceSynchronize();
        }
        Checked k = ask_exporter(kTargetCtl, 5, kMarkCtl, pattern(0, 5, salt_of(3)), "control_rw_write");
        result("check=control_rw_write obj_perm=%s cuda_import_map=%s cuda_access_flags=%s launch=%s sync=%s %s",
               perm_of_obj(ctl).c_str(), cuda_str(ce1).c_str(), flags.c_str(), cuda_str(launch).c_str(),
               cuda_str(sync).c_str(), seen_text(k, kMarkCtl).c_str());
        cuda_unmap(&m);
      }
    } else {
      result("check=control_rw_write skipped=no_rw_export");
    }

    const uint32_t old_val = pattern(0, half + 1001, salt_of(2));
    if (cfg.write_test == WT_RO) {
      const uint64_t wd = half + 1001;
      k_write_word<<<1, 1>>>(objs[0].map.ptr, wd, kMarkRo);
      cudaError_t launch = cudaGetLastError();
      cudaError_t sync = cudaDeviceSynchronize();
      cudaError_t after = cudaGetLastError();
      uint32_t back = 0;
      cudaError_t rb = cudaMemcpy(&back, objs[0].map.ptr + wd, 4, cudaMemcpyDeviceToHost);
      Checked k = ask_exporter(0, wd, kMarkRo, old_val, "ro_gpu_write");
      result("check=ro_gpu_write store=sm launch=%s sync=%s last_error=%s readback_err=%s readback=0x%08x "
             "unchanged_at_exporter=%d %s",
             cuda_str(launch).c_str(), cuda_str(sync).c_str(), cuda_str(after).c_str(), cuda_str(rb).c_str(),
             back, k.gpu_val == old_val ? 1 : 0, seen_text(k, kMarkRo).c_str());
    } else if (cfg.write_test == WT_MEMCPY) {
      const uint64_t wd = half + 1002;
      const uint32_t old2 = pattern(0, wd, salt_of(2));
      uint32_t v = kMarkMemcpy;
      cudaError_t cp = cudaMemcpy(objs[0].map.ptr + wd, &v, 4, cudaMemcpyHostToDevice);
      cudaError_t sync = cudaDeviceSynchronize();
      uint32_t back = 0;
      cudaError_t rb = cudaMemcpy(&back, objs[0].map.ptr + wd, 4, cudaMemcpyDeviceToHost);
      Checked k = ask_exporter(0, wd, kMarkMemcpy, old2, "ro_memcpy_write");
      result("check=ro_memcpy_write store=cudaMemcpyHostToDevice memcpy=%s sync=%s readback_err=%s readback=0x%08x "
             "unchanged_at_exporter=%d %s",
             cuda_str(cp).c_str(), cuda_str(sync).c_str(), cuda_str(rb).c_str(), back, k.gpu_val == old2 ? 1 : 0,
             seen_text(k, kMarkMemcpy).c_str());
    } else if (cfg.write_test == WT_DMABUF) {
      const uint64_t wd = half + 1003;
      const uint32_t old3 = pattern(0, wd, salt_of(2));
      int fd = -1;
      NvSciError e = NvSciBufObjGetDmaBufFd(objs[0].obj, &fd);
      if (e != NvSciError_Success) {
        result("check=dmabuf_gpu_write get_fd_err=%s", sci_str(e).c_str());
      } else {
        const char* mode = accmode(fd);
        int dfd = dup(fd);
        CUexternalMemory ext = nullptr;
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC hd{};
        hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD;
        hd.handle.fd = dfd;
        hd.size = size;
        hd.flags = 0;
        CUresult ri = cuImportExternalMemory(&ext, &hd);
        CUdeviceptr dp = 0;
        CUresult rm = CUDA_ERROR_NOT_INITIALIZED;
        if (ri == CUDA_SUCCESS) {
          CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd{};
          bd.offset = 0;
          bd.size = size;
          bd.flags = 0;
          rm = cuExternalMemoryGetMappedBuffer(&dp, ext, &bd);
        } else {
          close(dfd);
        }
        std::string flags = rm == CUDA_SUCCESS ? access_flags(reinterpret_cast<void*>(dp)) : "na";
        cudaError_t launch = cudaSuccess, sync = cudaSuccess;
        if (rm == CUDA_SUCCESS) {
          k_write_word<<<1, 1>>>(reinterpret_cast<uint32_t*>(dp), wd, kMarkDmabuf);
          launch = cudaGetLastError();
          sync = cudaDeviceSynchronize();
        }
        Checked k = ask_exporter(0, wd, kMarkDmabuf, old3, "dmabuf_gpu_write");
        result("check=dmabuf_gpu_write fd_mode=%s cu_import=%s cu_map=%s cuda_access_flags=%s launch=%s sync=%s "
               "unchanged_at_exporter=%d %s",
               mode, cu_str(ri).c_str(), cu_str(rm).c_str(), flags.c_str(), cuda_str(launch).c_str(),
               cuda_str(sync).c_str(), k.gpu_val == old3 ? 1 : 0, seen_text(k, kMarkDmabuf).c_str());
        close(fd);
      }
    }
    ReqAttr bye{0, 0};
    ipc.send_pod(M_BYE, bye);
    ipc.recv_pod<ReqAttr>(M_BYE);
  }

  void escalate(std::vector<ImpObj>& objs, NvSciBufAttrList recon, uint64_t size, uint64_t words,
                std::vector<NvSciBufObjIpcExportDescriptor>& extra) {
    NvSciBufObj obj0 = objs[0].obj;

    if (!extra.empty()) {
      NvSciBufObj o = nullptr;
      NvSciError e = NvSciBufObjIpcImport(ipc.h, &extra[0], recon, NvSciBufAccessPerm_ReadWrite, 0, &o);
      result("check=escalate path=ipc_import_minperm_readwrite err=%s obj_perm=%s", sci_str(e).c_str(),
             o != nullptr ? perm_of_obj(o).c_str() : "na");
      if (o != nullptr) NvSciBufObjFree(o);
    }

    if (extra.size() >= 2) {
      NvSciBufObj o = nullptr;
      NvSciError e = NvSciBufObjIpcImport(ipc.h, &extra[1], recon, NvSciBufAccessPerm_Auto, 0, &o);
      result("check=escalate path=ipc_import_minperm_auto err=%s obj_perm=%s", sci_str(e).c_str(),
             o != nullptr ? perm_of_obj(o).c_str() : "na");
      if (o != nullptr) NvSciBufObjFree(o);
    }

    {
      NvSciBufObj o = nullptr;
      NvSciError e = NvSciBufObjDupWithReducePerm(obj0, NvSciBufAccessPerm_ReadWrite, &o);
      result("check=escalate path=dup_with_reduce_perm_readwrite err=%s obj_perm=%s", sci_str(e).c_str(),
             o != nullptr ? perm_of_obj(o).c_str() : "na");
      if (o != nullptr) NvSciBufObjFree(o);
      o = nullptr;
      e = NvSciBufObjDupWithReducePerm(obj0, NvSciBufAccessPerm_Readonly, &o);
      result("check=escalate path=dup_with_reduce_perm_readonly err=%s obj_perm=%s", sci_str(e).c_str(),
             o != nullptr ? perm_of_obj(o).c_str() : "na");
      if (o != nullptr) NvSciBufObjFree(o);
    }

    {
      void* p = nullptr;
      NvSciError e = NvSciBufObjGetCpuPtr(obj0, &p);
      result("check=escalate path=get_cpu_ptr_readwrite err=%s ptr=%s", sci_str(e).c_str(), p != nullptr ? "set" : "null");
    }

    {
      const void* cp = nullptr;
      NvSciError e = NvSciBufObjGetConstCpuPtr(obj0, &cp);
      if (e != NvSciError_Success || cp == nullptr) {
        result("check=escalate path=get_const_cpu_ptr err=%s", sci_str(e).c_str());
      } else {
        std::string before = maps_entry(cp);
        const long pg = sysconf(_SC_PAGESIZE);
        void* page = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(cp) & ~static_cast<uintptr_t>(pg - 1));
        int mp = mprotect(page, static_cast<size_t>(pg), PROT_READ | PROT_WRITE);
        int mp_errno = mp == 0 ? 0 : errno;
        volatile uint32_t* target = const_cast<volatile uint32_t*>(static_cast<const volatile uint32_t*>(cp)) + (words - 1);
        int sig = guarded_store(target, kMarkCpu);
        if (mp == 0) mprotect(page, static_cast<size_t>(pg), PROT_READ);
        std::string seen = "na";
        if (sig == 0) {
          Checked k = ask_exporter(0, words - 1, kMarkCpu, pattern(0, words - 1, salt_of(2)), "const_cpu_ptr_store");
          seen = seen_text(k, kMarkCpu);
        }
        result("check=escalate path=const_cpu_ptr_store err=%s maps=%s mprotect_rw=%s store=%s %s",
               sci_str(e).c_str(), before.c_str(), mp == 0 ? "ok" : std::strerror(mp_errno),
               sig == 0 ? "executed" : (sig == SIGSEGV ? "SIGSEGV" : (sig == SIGBUS ? "SIGBUS" : "signal")),
               seen.c_str());
      }
    }

    {
      int fd = -1;
      NvSciError e = NvSciBufObjGetDmaBufFd(obj0, &fd);
      if (e != NvSciError_Success) {
        result("check=escalate path=dmabuf_fd err=%s", sci_str(e).c_str());
      } else {
        const char* mode = accmode(fd);
        void* rwp = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        int rw_errno = rwp == MAP_FAILED ? errno : 0;
        void* rop = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        int ro_errno = rop == MAP_FAILED ? errno : 0;
        std::string seen = "na";
        std::string store = "not_tried";
        if (rwp != MAP_FAILED) {
          int sig = guarded_store(static_cast<volatile uint32_t*>(rwp) + (words - 2), kMarkDmaCpu);
          store = sig == 0 ? "executed" : (sig == SIGSEGV ? "SIGSEGV" : "SIGBUS");
          if (sig == 0) {
            Checked k = ask_exporter(0, words - 2, kMarkDmaCpu, pattern(0, words - 2, salt_of(2)), "dmabuf_mmap_store");
            seen = seen_text(k, kMarkDmaCpu);
          }
          munmap(rwp, size);
        }
        int mp = -1, mp_errno = 0;
        if (rop != MAP_FAILED) {
          mp = mprotect(rop, 4096, PROT_READ | PROT_WRITE);
          mp_errno = mp == 0 ? 0 : errno;
          munmap(rop, size);
        }
        result("check=escalate path=dmabuf_fd err=%s fd_mode=%s mmap_rw=%s mmap_ro=%s mprotect_ro_to_rw=%s store=%s %s",
               sci_str(e).c_str(), mode, rwp == MAP_FAILED ? std::strerror(rw_errno) : "ok",
               rop == MAP_FAILED ? std::strerror(ro_errno) : "ok",
               rop == MAP_FAILED ? "na" : (mp == 0 ? "ok" : std::strerror(mp_errno)), store.c_str(), seen.c_str());
        close(fd);
      }
    }

    {
      CUmemAccessDesc ad{};
      ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      ad.location.id = 0;
      ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      CUresult r = cuMemSetAccess(reinterpret_cast<CUdeviceptr>(objs[0].map.ptr), size, &ad, 1);
      result("check=escalate path=cu_mem_set_access_readwrite err=%s flags_after=%s", cu_str(r).c_str(),
             access_flags(objs[0].map.ptr).c_str());
    }

    {
      CUmemGenericAllocationHandle hnd = 0;
      CUresult r = cuMemRetainAllocationHandle(&hnd, objs[0].map.ptr);
      result("check=escalate path=cu_mem_retain_allocation_handle err=%s", cu_str(r).c_str());
      if (r == CUDA_SUCCESS) cuMemRelease(hnd);
    }

    cudaError_t left = cudaGetLastError();
    result("check=escalate path=done cuda_last_error=%s", cuda_str(left).c_str());
  }
};

struct ExpObj {
  NvSciBufObj obj = nullptr;
  CudaMap map;
  void* cpu = nullptr;
};

struct RepTimes {
  double attr_ms, reconcile_ms, alloc_ms, exp_cuda_ms, fill_ms, export_ms, send_ms, e2e_ms;
  Mapped imp;
  double verify_ms, imp_release_ms, exp_release_ms;
};

struct Exporter {
  Ipc ipc;
  NvSciBufModule mod = nullptr;
  NvSciRmGpuId gpu{};
  Config cfg{};
  pid_t child = -1;
  bool cpu_sw_coherency = false;

  void fill(std::vector<ExpObj>& objs, uint32_t** dptrs, uint64_t begin, uint64_t end, uint32_t salt) {
    if (cfg.fill_cpu != 0U) {
      for (size_t o = 0; o < objs.size(); ++o) {
        uint32_t* p = static_cast<uint32_t*>(objs[o].cpu);
        for (uint64_t w = begin; w < end; ++w) p[w] = pattern(static_cast<uint32_t>(o), w, salt);
        if (cpu_sw_coherency) sci_check(NvSciBufObjFlushCpuCacheRange(objs[o].obj, begin * 4, (end - begin) * 4), "flush");
      }
    } else {
      k_fill<<<grid_for(end - begin, objs.size()), 256>>>(dptrs, begin, end, salt);
      cuda_check(cudaGetLastError(), "fill_launch");
      cuda_check(cudaDeviceSynchronize(), "fill_sync");
    }
  }

  void open_objects(std::vector<ExpObj>& objs, uint64_t size) {
    for (auto& o : objs) {
      cuda_check(cuda_import(o.obj, size, &o.map), "exp_cuda_import");
      cuda_check(cuda_map(size, &o.map), "exp_cuda_map");
      if (cfg.exp_cpu != 0U) sci_check(NvSciBufObjGetCpuPtr(o.obj, &o.cpu), "exp_cpu_ptr");
    }
  }

  void close_objects(std::vector<ExpObj>& objs) {
    for (auto& o : objs) {
      cuda_unmap(&o.map);
      if (o.obj != nullptr) NvSciBufObjFree(o.obj);
      o.obj = nullptr;
    }
  }

  int run(const char* self, const char* ep_exp, const char* ep_imp) {
    NvSciError e = NvSciIpcInit();
    if (e != NvSciError_Success) {
      result("stage=ipc_init err=%s", sci_str(e).c_str());
      return 3;
    }
    if (!ipc.open(ep_exp)) return 3;
    sci_check(NvSciBufModuleOpen(&mod), "buf_module_open");
    start_cuda();
    gpu = gpu_id_of_device(0);
    result("config objs=%llu size=%llu reps=%u check=%u write_test=%s escalate=%u fill=%s exp_cpu=%u imp_cpu=%u "
           "main_perm=%s ep_exp=%s ep_imp=%s frame_size=%u frames=%u gpu_uuid=%s",
           static_cast<unsigned long long>(cfg.objs), static_cast<unsigned long long>(cfg.size), cfg.reps, cfg.check,
           write_test_name(cfg.write_test), cfg.escalate, cfg.fill_cpu != 0U ? "cpu" : "gpu", cfg.exp_cpu, cfg.imp_cpu,
           cfg.main_rw != 0U ? "ReadWrite" : "Readonly", ep_exp, ep_imp, ipc.fs, ipc.nframes, uuid_text(gpu).c_str());

    std::string case_arg = g_case;
    char* args[] = {const_cast<char*>(self), const_cast<char*>("import"), const_cast<char*>("--ep"),
                    const_cast<char*>(ep_imp), const_cast<char*>("--case"), const_cast<char*>(case_arg.c_str()),
                    nullptr};
    int sp = posix_spawn(&child, self, nullptr, nullptr, args, environ);
    if (sp != 0) fatal("posix_spawn", std::strerror(sp));
    ipc.peer = child;
    if (!ipc.connect(30.0)) {
      result("stage=ipc_connect status=timeout");
      int st = 0;
      if (waitpid(child, &st, WNOHANG) == child) {
        result("stage=ipc_connect importer_exit=%d", WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st));
      } else {
        kill(child, SIGTERM);
        waitpid(child, &st, 0);
      }
      return 3;
    }
    ipc.send_pod(M_CONFIG, cfg);
    Hello h = ipc.recv_pod<Hello>(M_HELLO);
    result("stage=connected importer_pid=%d importer_gpu_uuid=%s", h.pid, h.gpu);

    std::vector<RepTimes> reps;
    for (uint32_t r = 0; r < cfg.reps; ++r) reps.push_back(one_rep(static_cast<int>(r), false));
    if (cfg.reps > 0) summary(reps);
    if (cfg.check != 0U) {
      one_rep(-1, true);
    } else {
      ReqAttr bye{0, 0};
      ipc.send_pod(M_BYE, bye);
    }
    int st = 0;
    ipc.peer = -1;
    waitpid(child, &st, 0);
    result("stage=end importer_exit=%s%d select_timeouts=%ld", WIFEXITED(st) ? "code:" : "signal:",
           WIFEXITED(st) ? WEXITSTATUS(st) : WTERMSIG(st), ipc.select_timeouts);
    NvSciIpcCloseEndpointSafe(ipc.h, false);
    NvSciBufModuleClose(mod);
    NvSciIpcDeinit();
    return 0;
  }

  void summary(const std::vector<RepTimes>& reps) {
    const double n = static_cast<double>(cfg.objs);
    auto line = [&](const char* name, double (*get)(const RepTimes&)) {
      std::vector<double> v;
      for (const auto& r : reps) v.push_back(get(r));
      const double m = median(v);
      const double lo = *std::min_element(v.begin(), v.end());
      const double hi = *std::max_element(v.begin(), v.end());
      result("kind=median step=%s objs=%llu size=%llu reps=%zu total_ms=%.3f per_obj_us=%.2f min_ms=%.3f max_ms=%.3f",
             name, static_cast<unsigned long long>(cfg.objs), static_cast<unsigned long long>(cfg.size), v.size(), m,
             1000.0 * m / n, lo, hi);
    };
    line("attr_exchange", [](const RepTimes& r) { return r.attr_ms; });
    line("reconcile", [](const RepTimes& r) { return r.reconcile_ms; });
    line("alloc", [](const RepTimes& r) { return r.alloc_ms; });
    line("reconcile_alloc", [](const RepTimes& r) { return r.reconcile_ms + r.alloc_ms; });
    line("exporter_cuda_import_map", [](const RepTimes& r) { return r.exp_cuda_ms; });
    line("fill", [](const RepTimes& r) { return r.fill_ms; });
    line("export", [](const RepTimes& r) { return r.export_ms; });
    line("send_descriptors", [](const RepTimes& r) { return r.send_ms; });
    line("recv_descriptors", [](const RepTimes& r) { return r.imp.recv_ms; });
    line("import_attr", [](const RepTimes& r) { return r.imp.imp_attr_ms; });
    line("import_obj", [](const RepTimes& r) { return r.imp.imp_obj_ms; });
    line("cuda_import", [](const RepTimes& r) { return r.imp.cuda_import_ms; });
    line("cuda_map", [](const RepTimes& r) { return r.imp.cuda_map_ms; });
    line("importer_attach", [](const RepTimes& r) {
      return r.imp.imp_attr_ms + r.imp.imp_obj_ms + r.imp.cuda_import_ms + r.imp.cuda_map_ms;
    });
    line("export_to_mapped_e2e", [](const RepTimes& r) { return r.e2e_ms; });
    line("importer_verify", [](const RepTimes& r) { return r.verify_ms; });
    line("importer_release", [](const RepTimes& r) { return r.imp_release_ms; });
    line("exporter_release", [](const RepTimes& r) { return r.exp_release_ms; });
  }

  RepTimes one_rep(int rep, bool check) {
    RepTimes t{};
    ReqAttr req{rep, check ? 1U : 0U};
    Clock::time_point t0 = Clock::now();
    ipc.send_pod(M_REQ_ATTR, req);
    std::vector<uint8_t> am;
    ipc.recv(M_ATTR, am);
    Reader ar{am.data(), am.size()};
    uint32_t count = ar.pod<uint32_t>();
    std::vector<NvSciBufAttrList> peer(count, nullptr);
    for (uint32_t i = 0; i < count; ++i) {
      uint64_t len = ar.pod<uint64_t>();
      const uint8_t* d = ar.take(len);
      sci_check(NvSciBufAttrListIpcImportUnreconciled(mod, ipc.h, d, len, &peer[i]), "attr_import_unreconciled");
    }
    t.attr_ms = ms_since(t0);

    t0 = Clock::now();
    NvSciBufAttrList own = make_list(mod, cfg.size, NvSciBufAccessPerm_ReadWrite, cfg.exp_cpu != 0U, gpu);
    NvSciBufAttrList in[2] = {own, peer[0]};
    NvSciBufAttrList recon = nullptr, conflict = nullptr;
    NvSciError e = NvSciBufAttrListReconcile(in, 2, &recon, &conflict);
    if (e != NvSciError_Success) fatal("reconcile", sci_str(e));
    t.reconcile_ms = ms_since(t0);
    const uint64_t size = size_of_list(recon);
    cpu_sw_coherency = bool_attr(recon, NvSciBufGeneralAttrKey_CpuNeedSwCacheCoherency) == "1";

    std::vector<ExpObj> objs(cfg.objs);
    t0 = Clock::now();
    for (auto& o : objs) sci_check(NvSciBufObjAlloc(recon, &o.obj), "obj_alloc");
    t.alloc_ms = ms_since(t0);

    t0 = Clock::now();
    open_objects(objs, size);
    t.exp_cuda_ms = ms_since(t0);
    std::vector<uint32_t*> ptrs(objs.size());
    for (size_t i = 0; i < objs.size(); ++i) ptrs[i] = objs[i].map.ptr;
    uint32_t** dptrs = upload_ptrs(ptrs);
    const uint64_t words = size / 4;
    const uint64_t half = words / 2;
    t0 = Clock::now();
    if (check) {
      fill(objs, dptrs, 0, half, salt_of(1));
      fill(objs, dptrs, half, words, salt_of(0));
    } else {
      fill(objs, dptrs, 0, words, salt_of(1));
    }
    t.fill_ms = ms_since(t0);

    NvSciBufAttrList recon_ctl = nullptr;
    std::vector<ExpObj> ctl(check ? 1 : 0);
    std::vector<NvSciBufObjIpcExportDescriptor> extra;
    NvSciBufObjIpcExportDescriptor ctl_desc{};
    bool has_ctl = false;
    if (check) {
      result("check=attrs list=exporter_reconciled %s", attr_summary(recon).c_str());
      NvSciBufAttrValAccessPerm mp = NvSciBufAccessPerm_Invalid;
      e = NvSciBufObjGetMaxPerm(objs[0].obj, ipc.h, &mp);
      result("check=exporter_max_perm_for_peer err=%s perm=%s", sci_str(e).c_str(), perm_name(mp));
      {
        NvSciBufObj dup = nullptr;
        NvSciError ed = NvSciBufObjDupWithReducePerm(objs[0].obj, NvSciBufAccessPerm_Readonly, &dup);
        CudaMap dm;
        cudaError_t ci = ed == NvSciError_Success ? cuda_import(dup, size, &dm) : cudaErrorInvalidValue;
        cudaError_t cm = ci == cudaSuccess ? cuda_map(size, &dm) : cudaErrorInvalidValue;
        cudaGetLastError();
        result("check=exporter_local_readonly_dup dup_err=%s dup_perm=%s cuda_import=%s cuda_map=%s",
               sci_str(ed).c_str(), dup != nullptr ? perm_of_obj(dup).c_str() : "na", cuda_str(ci).c_str(),
               cuda_str(cm).c_str());
        if (cm != cudaSuccess) dm.ptr = nullptr;
        cuda_unmap(&dm);
        if (dup != nullptr) NvSciBufObjFree(dup);
      }

      NvSciBufObj probe = nullptr;
      sci_check(NvSciBufObjAlloc(recon, &probe), "probe_alloc");
      NvSciBufObjIpcExportDescriptor pd{};
      NvSciError e_rw = NvSciBufObjIpcExport(probe, NvSciBufAccessPerm_ReadWrite, ipc.h, &pd);
      NvSciError e_auto = NvSciBufObjIpcExport(probe, NvSciBufAccessPerm_Auto, ipc.h, &pd);
      result("check=exporter_export_readwrite_to_readonly_peer err=%s export_auto_err=%s", sci_str(e_rw).c_str(),
             sci_str(e_auto).c_str());
      NvSciBufObjFree(probe);
      if (count >= 2) {
        NvSciBufAttrList in2[2] = {own, peer[1]};
        NvSciBufAttrList conflict2 = nullptr;
        e = NvSciBufAttrListReconcile(in2, 2, &recon_ctl, &conflict2);
        if (e == NvSciError_Success) {
          sci_check(NvSciBufObjAlloc(recon_ctl, &ctl[0].obj), "ctl_alloc");
          open_objects(ctl, size);
          uint32_t** cptr = upload_ptrs({ctl[0].map.ptr});
          k_fill<<<grid_for(words, 1), 256>>>(cptr, 0, words, salt_of(3));
          cuda_check(cudaDeviceSynchronize(), "ctl_fill");
          cudaFree(cptr);
          NvSciError ec = NvSciBufObjIpcExport(ctl[0].obj, NvSciBufAccessPerm_ReadWrite, ipc.h, &ctl_desc);
          result("check=exporter_export_control_readwrite err=%s", sci_str(ec).c_str());
          has_ctl = ec == NvSciError_Success;
        } else {
          result("check=exporter_reconcile_control err=%s", sci_str(e).c_str());
        }
      }
      if (cfg.escalate != 0U) {
        extra.resize(2);
        for (auto& d : extra) sci_check(NvSciBufObjIpcExport(objs[0].obj, NvSciBufAccessPerm_Readonly, ipc.h, &d), "extra_export");
      }
    }

    t0 = Clock::now();
    void* rdesc = nullptr;
    size_t rlen = 0;
    sci_check(NvSciBufAttrListIpcExportReconciled(recon, ipc.h, &rdesc, &rlen), "attr_export_reconciled");
    std::vector<NvSciBufObjIpcExportDescriptor> descs(objs.size());
    for (size_t i = 0; i < objs.size(); ++i) {
      e = NvSciBufObjIpcExport(objs[i].obj, cfg.main_rw != 0U ? NvSciBufAccessPerm_ReadWrite : NvSciBufAccessPerm_Readonly,
                               ipc.h, &descs[i]);
      if (e != NvSciError_Success) fatal("obj_export", "object " + std::to_string(i) + " " + sci_str(e));
    }
    t.export_ms = ms_since(t0);
    const Clock::time_point t_export = t0;
    void* cdesc = nullptr;
    size_t clen = 0;
    if (has_ctl) sci_check(NvSciBufAttrListIpcExportReconciled(recon_ctl, ipc.h, &cdesc, &clen), "attr_export_ctl");

    Writer w;
    ObjsHdr oh{};
    oh.rep = rep;
    oh.check = check ? 1U : 0U;
    oh.n = objs.size();
    oh.len_recon = rlen;
    oh.len_recon_ctl = has_ctl ? clen : 0;
    oh.has_ctl = has_ctl ? 1U : 0U;
    oh.n_extra = static_cast<uint32_t>(extra.size());
    w.pod(oh);
    w.put(rdesc, rlen);
    if (has_ctl) w.put(cdesc, clen);
    for (const auto& d : descs) w.pod(d);
    if (has_ctl) w.pod(ctl_desc);
    for (const auto& d : extra) w.pod(d);
    NvSciBufAttrListFreeDesc(rdesc);
    if (cdesc != nullptr) NvSciBufAttrListFreeDesc(cdesc);
    t0 = Clock::now();
    ipc.send(M_OBJS, w.b.data(), w.b.size());
    t.send_ms = ms_since(t0);
    t.imp = ipc.recv_pod<Mapped>(M_MAPPED);
    t.e2e_ms = ms_since(t_export);

    if (!check) {
      Verified v = ipc.recv_pod<Verified>(M_VERIFIED);
      t.verify_ms = v.verify_ms;
      ipc.send_pod(M_RELEASE, req);
      Released rel = ipc.recv_pod<Released>(M_RELEASED);
      t.imp_release_ms = rel.release_ms;
      Clock::time_point tr = Clock::now();
      cudaFree(dptrs);
      close_objects(objs);
      t.exp_release_ms = ms_since(tr);
      NvSciBufAttrListFree(recon);
      if (conflict != nullptr) NvSciBufAttrListFree(conflict);
      NvSciBufAttrListFree(own);
      for (auto l : peer) NvSciBufAttrListFree(l);
      result("kind=rep rep=%d objs=%llu size=%llu attr_ms=%.3f reconcile_ms=%.3f alloc_ms=%.3f exp_cuda_ms=%.3f "
             "fill_ms=%.3f export_ms=%.3f send_ms=%.3f recv_ms=%.3f imp_attr_ms=%.3f imp_obj_ms=%.3f "
             "cuda_import_ms=%.3f cuda_map_ms=%.3f e2e_ms=%.3f verify_ms=%.3f imp_release_ms=%.3f exp_release_ms=%.3f "
             "verify_good=%llu verify_bad=%llu mapped_objs=%u map_err=%s",
             rep, static_cast<unsigned long long>(cfg.objs), static_cast<unsigned long long>(size), t.attr_ms,
             t.reconcile_ms, t.alloc_ms, t.exp_cuda_ms, t.fill_ms, t.export_ms, t.send_ms, t.imp.recv_ms,
             t.imp.imp_attr_ms, t.imp.imp_obj_ms, t.imp.cuda_import_ms, t.imp.cuda_map_ms, t.e2e_ms, t.verify_ms,
             t.imp_release_ms, t.exp_release_ms, static_cast<unsigned long long>(v.good),
             static_cast<unsigned long long>(v.other_epoch + v.bad), t.imp.mapped_objs,
             cuda_str(static_cast<cudaError_t>(t.imp.map_err)).c_str());
      return t;
    }

    result("kind=check_rep objs=%llu size=%llu attr_ms=%.3f reconcile_ms=%.3f alloc_ms=%.3f export_ms=%.3f "
           "send_ms=%.3f imp_attr_ms=%.3f imp_obj_ms=%.3f cuda_import_ms=%.3f cuda_map_ms=%.3f e2e_ms=%.3f "
           "mapped_objs=%u map_err=%s",
           static_cast<unsigned long long>(cfg.objs), static_cast<unsigned long long>(size), t.attr_ms,
           t.reconcile_ms, t.alloc_ms, t.export_ms, t.send_ms, t.imp.imp_attr_ms, t.imp.imp_obj_ms,
           t.imp.cuda_import_ms, t.imp.cuda_map_ms, t.e2e_ms, t.imp.mapped_objs,
           cuda_str(static_cast<cudaError_t>(t.imp.map_err)).c_str());

    for (;;) {
      std::vector<uint8_t> b;
      uint32_t type = ipc.recv_any(b);
      if (type == M_BYE) {
        ReqAttr ack{0, 0};
        ipc.send_pod(M_BYE, ack);
        ipc.peer = -1;
        break;
      }
      if (type == M_UPDATE_REQ) {
        Clock::time_point tu = Clock::now();
        fill(objs, dptrs, half, words, salt_of(2));
        Updated u{ms_since(tu)};
        ipc.send_pod(M_UPDATED, u);
        continue;
      }
      if (type == M_CHECK_WORD && b.size() == sizeof(CheckWord)) {
        CheckWord c{};
        std::memcpy(&c, b.data(), sizeof c);
        ExpObj& o = c.target == kTargetCtl ? ctl[0] : objs[c.target];
        Checked k{};
        cudaError_t ge = cudaMemcpy(&k.gpu_val, o.map.ptr + c.word, 4, cudaMemcpyDeviceToHost);
        k.gpu_status = static_cast<int32_t>(ge);
        if (cfg.exp_cpu != 0U && o.cpu != nullptr) {
          if (cpu_sw_coherency) NvSciBufObjFlushCpuCacheRange(o.obj, c.word * 4, 4);
          k.cpu_val = *(static_cast<volatile uint32_t*>(o.cpu) + c.word);
          k.cpu_status = 0;
        } else {
          k.cpu_status = -1;
        }
        char cpu_text[16] = "na";
        if (k.cpu_status == 0) std::snprintf(cpu_text, sizeof cpu_text, "0x%08x", k.cpu_val);
        result("check=exporter_view what=%s target=%s word=%llu marker=0x%08x before=0x%08x gpu_val=0x%08x gpu_err=%s "
               "cpu_val=%s seen_gpu=%s",
               c.what, c.target == kTargetCtl ? "control" : "ro_obj", static_cast<unsigned long long>(c.word), c.marker,
               c.expect_old, k.gpu_val, cuda_str(ge).c_str(), cpu_text,
               k.gpu_val == c.marker ? "yes" : (k.gpu_val == c.expect_old ? "no_unchanged" : "no_other"));
        ipc.send_pod(M_CHECKED, k);
        continue;
      }
      fatal("exporter_check_loop", "unexpected message " + std::to_string(type));
    }

    uint32_t v0 = 0;
    cudaError_t ce = cudaMemcpy(&v0, objs[0].map.ptr, 4, cudaMemcpyDeviceToHost);
    unsigned long long* dc = nullptr;
    cuda_check(cudaMalloc(&dc, 3 * sizeof(unsigned long long)), "exp_counts");
    Counts after = gpu_verify(dptrs, objs.size(), 0, half, salt_of(1), salt_of(0), dc);
    cudaFree(dc);
    result("check=exporter_after_importer cuda_memcpy=%s word0_ok=%d first_half_good=%llu first_half_bad=%llu "
           "verify_err=%s",
           cuda_str(ce).c_str(), v0 == pattern(0, 0, salt_of(1)) ? 1 : 0, after.good,
           after.other_epoch + after.bad, cuda_str(after.err).c_str());
    cudaFree(dptrs);
    close_objects(objs);
    close_objects(ctl);
    if (recon_ctl != nullptr) NvSciBufAttrListFree(recon_ctl);
    NvSciBufAttrListFree(recon);
    NvSciBufAttrListFree(own);
    for (auto l : peer) NvSciBufAttrListFree(l);
    return t;
  }
};

uint64_t parse_size(const char* s) {
  char* end = nullptr;
  unsigned long long v = std::strtoull(s, &end, 10);
  if (end != nullptr && (*end == 'M' || *end == 'm')) v <<= 20;
  if (end != nullptr && (*end == 'K' || *end == 'k')) v <<= 10;
  if (end != nullptr && (*end == 'G' || *end == 'g')) v <<= 30;
  return v;
}

}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s export|import [options]\n", argv[0]);
    return 1;
  }
  const std::string mode = argv[1];
  const char* ep_exp = "ipc_test_c_0";
  const char* ep_imp = "ipc_test_c_1";
  const char* ep = nullptr;
  Config cfg{};
  cfg.objs = 1;
  cfg.size = 2ULL << 20;
  cfg.reps = 10;
  cfg.check = 1;
  cfg.write_test = WT_RO;
  cfg.escalate = 1;
  cfg.fill_cpu = 0;
  cfg.exp_cpu = 0;
  cfg.imp_cpu = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const char* v = argv[i + 1];
    if (k == "--objs") cfg.objs = std::strtoull(v, nullptr, 10);
    else if (k == "--size") cfg.size = parse_size(v);
    else if (k == "--reps") cfg.reps = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--check") cfg.check = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--escalate") cfg.escalate = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--fill") cfg.fill_cpu = std::string(v) == "cpu" ? 1U : 0U;
    else if (k == "--exp-cpu") cfg.exp_cpu = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--imp-cpu") cfg.imp_cpu = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    else if (k == "--main-perm") cfg.main_rw = std::string(v) == "rw" ? 1U : 0U;
    else if (k == "--write-test") {
      const std::string s = v;
      cfg.write_test = s == "ro" ? WT_RO : s == "memcpy" ? WT_MEMCPY : s == "dmabuf" ? WT_DMABUF : WT_NONE;
    } else if (k == "--ep-exp") ep_exp = v;
    else if (k == "--ep-imp") ep_imp = v;
    else if (k == "--ep") ep = v;
    else if (k == "--case") g_case = v;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 1;
    }
  }
  if (cfg.fill_cpu != 0U) cfg.exp_cpu = 1;
  if (cfg.objs == 0 || cfg.objs > 65535 || cfg.size < (64ULL << 10)) {
    std::fprintf(stderr, "need 1 <= objs <= 65535 and size >= 64K\n");
    return 1;
  }

  if (mode == "import") {
    g_role = "importer";
    if (ep == nullptr) return 1;
    NvSciError e = NvSciIpcInit();
    if (e != NvSciError_Success) {
      result("stage=ipc_init err=%s", sci_str(e).c_str());
      return 3;
    }
    Importer imp;
    if (!imp.ipc.open(ep)) return 3;
    if (!imp.ipc.connect(30.0)) {
      result("stage=ipc_connect status=timeout");
      return 3;
    }
    imp.run();
    NvSciIpcCloseEndpointSafe(imp.ipc.h, false);
    NvSciIpcDeinit();
    return 0;
  }
  if (mode != "export") return 1;
  char self[PATH_MAX] = {0};
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n <= 0) return 1;
  Exporter ex;
  ex.cfg = cfg;
  return ex.run(self, ep_exp, ep_imp);
}
