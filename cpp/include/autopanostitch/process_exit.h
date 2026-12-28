#ifndef AUTOPANOSTITCH_PROCESS_EXIT_H_
#define AUTOPANOSTITCH_PROCESS_EXIT_H_

namespace autopanostitch {

/// Ends a program that uses this library; on Windows, use it instead of `return` in main().
///
/// The normal end of a Windows process stops all threads and then calls every DLL a last time. A
/// library of the NVIDIA driver (NvMessageBus.dll) sometimes never returns from that call, so that
/// a finished program kept running and could not be stopped any more. This class ends the process
/// without these calls; Windows releases the memory, files and GPUs all the same.
class ProcessExit {
 public:
  /// Write what is left in the output streams and end the process with an exit code; to be called
  /// at the end of main(), when all files are closed.
  /// @param code Exit code; 0: no error.
  [[noreturn]] static void leave(int code);

  /// End the process in the same way when the user presses Ctrl+C or closes the window; to be
  /// called at the start of main(). Changes nothing on other systems.
  static void handle_interrupts();
};

}  // namespace autopanostitch

#endif  // AUTOPANOSTITCH_PROCESS_EXIT_H_
