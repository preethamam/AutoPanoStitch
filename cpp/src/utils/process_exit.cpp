#include "autopanostitch/process_exit.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace autopanostitch {

#ifdef _WIN32
namespace {

/// Ends the process at once; Windows calls it for Ctrl+C and when the window is closed.
/// @return Never returns to Windows.
BOOL WINAPI stop(DWORD /*event*/) {
  constexpr UINT stopped_by_user = 0xC000013A;  // STATUS_CONTROL_C_EXIT, as without this function
  TerminateProcess(GetCurrentProcess(), stopped_by_user);
  return TRUE;
}

}  // namespace
#endif

void ProcessExit::leave(int code) {
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
#ifdef _WIN32
  TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
  std::exit(code);
}

void ProcessExit::handle_interrupts() {
#ifdef _WIN32
  SetConsoleCtrlHandler(stop, TRUE);
#endif
}

}  // namespace autopanostitch
