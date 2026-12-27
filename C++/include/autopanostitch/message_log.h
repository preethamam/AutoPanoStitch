#pragma once

#include <format>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace autopanostitch {

/// Collects the messages of the calculations, or passes them on at once. Classes that
/// calculate never print themselves. Several threads can use one object.
class MessageLog {
 public:
  using Sink = std::function<void(std::string_view)>;

  /// Keep the messages; text() returns them.
  MessageLog() = default;
  /// Pass every message to `sink` instead.
  explicit MessageLog(Sink sink) : sink_{std::move(sink)} {}

  template <typename... Values>
  void add(std::format_string<Values...> format, Values&&... values) {
    write(std::format(format, std::forward<Values>(values)...));
  }

  /// A message that starts with "Warning: " and ends with a new line.
  template <typename... Values>
  void warn(std::format_string<Values...> format, Values&&... values) {
    write("Warning: " + std::format(format, std::forward<Values>(values)...) + "\n");
  }

  /// Append the messages of another log.
  void append(const MessageLog& other) { write(other.text()); }

  [[nodiscard]] std::string text() const;

 private:
  void write(std::string_view text);

  Sink sink_;
  mutable std::mutex mutex_;
  std::string text_;
};

}  // namespace autopanostitch
