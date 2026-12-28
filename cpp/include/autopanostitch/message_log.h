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
  /// Function that receives each message; a message can have several lines.
  using Sink = std::function<void(std::string_view)>;

  /// Keep the messages; text() returns them.
  MessageLog() = default;
  /// Pass every message to `sink` instead.
  /// @param sink Is called by one thread at a time.
  explicit MessageLog(Sink sink) : sink_{std::move(sink)} {}

  /// Add a message as it is, without a new line at its end.
  /// @param format Text with placeholders, as for std::format.
  /// @param values Values for the placeholders.
  template <typename... Values>
  void add(std::format_string<Values...> format, Values&&... values) {
    write(std::format(format, std::forward<Values>(values)...));
  }

  /// A message that starts with "Warning: " and ends with a new line.
  /// @param format Text with placeholders, as for std::format.
  /// @param values Values for the placeholders.
  template <typename... Values>
  void warn(std::format_string<Values...> format, Values&&... values) {
    write("Warning: " + std::format(format, std::forward<Values>(values)...) + "\n");
  }

  /// Append the messages of another log.
  /// @param other Log that keeps its messages, that is, one without a sink.
  void append(const MessageLog& other) { write(other.text()); }

  /// @return All messages so far; empty if they are passed on.
  [[nodiscard]] std::string text() const;

 private:
  /// Keep a message or pass it on; one thread at a time.
  /// @param text The finished message.
  void write(std::string_view text);

  Sink sink_;
  mutable std::mutex mutex_;
  std::string text_;
};

}  // namespace autopanostitch
