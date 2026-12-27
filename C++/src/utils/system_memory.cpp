#include "utils/system_memory.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace autopanostitch {

double SystemMemory::free_gigabytes() {
  constexpr double gigabyte = 1024.0 * 1024 * 1024;
#ifdef _WIN32
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  return GlobalMemoryStatusEx(&status) != 0 ? static_cast<double>(status.ullAvailPhys) / gigabyte : 0;
#elif defined(_SC_AVPHYS_PAGES)
  return static_cast<double>(sysconf(_SC_AVPHYS_PAGES)) * static_cast<double>(sysconf(_SC_PAGESIZE)) / gigabyte;
#else
  return static_cast<double>(sysconf(_SC_PHYS_PAGES)) * static_cast<double>(sysconf(_SC_PAGESIZE)) / gigabyte /
         2;  // macOS: a guess
#endif
}

}  // namespace autopanostitch
