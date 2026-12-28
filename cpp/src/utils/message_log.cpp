#include "autopanostitch/message_log.h"

namespace autopanostitch {

std::string MessageLog::text() const {
  const std::scoped_lock lock{mutex_};
  return text_;
}

void MessageLog::write(std::string_view text) {
  const std::scoped_lock lock{mutex_};
  if (sink_) {
    sink_(text);
  } else {
    text_ += text;
  }
}

}  // namespace autopanostitch
