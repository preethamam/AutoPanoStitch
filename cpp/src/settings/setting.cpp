#include "autopanostitch/setting.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

namespace autopanostitch {
namespace {

/// Conversion between text and the types of the settings.
class TextConverter {
 public:
  /// The text in lower case; only the letters A to Z change.
  /// @param text Text to change.
  /// @return The changed text.
  static std::string lower(std::string text) {
    std::ranges::transform(text, text.begin(),
                           [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
    return text;
  }

  /// Value of a text; nothing if it is not of this type.
  /// @param text Text from a file or the command line.
  /// @return The value.
  template <typename T>
  static std::optional<T> parse(const std::string& text) {
    if constexpr (std::is_same_v<T, std::string>) {
      return text;
    } else if constexpr (std::is_same_v<T, bool>) {
      const std::string value = lower(text);
      if (value == "true") return true;
      if (value == "false") return false;
      return std::nullopt;
    } else {
      const std::string value = lower(text);
      if (value == ".inf" || value == "inf") {
        return std::is_same_v<T, int> ? std::numeric_limits<T>::max() : std::numeric_limits<T>::infinity();
      }
      T number{};
      const char* end = value.data() + value.size();
      const auto [stop, error] = std::from_chars(value.data(), end, number);
      if (error != std::errc{} || stop != end) return std::nullopt;
      return number;
    }
  }

  /// Text of a value, with ".inf" for infinite or largest values.
  /// @param value Value to write.
  /// @return The text.
  template <typename T>
  static std::string format(const T& value) {
    if constexpr (std::is_same_v<T, std::string>) {
      return value;
    } else if constexpr (std::is_same_v<T, bool>) {
      return value ? "true" : "false";
    } else {
      if (value == std::numeric_limits<T>::max() ||
          (std::is_same_v<T, double> && std::isinf(static_cast<double>(value))))
        return ".inf";
      char buffer[64];
      const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
      return {buffer, result.ptr};
    }
  }
};

/// Tells whether a type is a list, and the type of its entries.
template <typename T>
struct ListTraits {
  static constexpr bool is_list = false;
};
template <typename E>
struct ListTraits<std::vector<E>> {
  static constexpr bool is_list = true;
  using Element = E;
};

}  // namespace

void AnySetting::fail(const std::string& wrong_value) const {
  throw SettingsError("The setting " + key_ + " cannot be \"" + wrong_value + "\". Allowed: " + allowed_ + ".");
}

template <typename T>
void Setting<T>::assign_text(const std::vector<std::string>& parts) {
  std::string all;
  for (const std::string& part : parts) all += (all.empty() ? "" : ", ") + part;

  if constexpr (ListTraits<T>::is_list) {
    T list;
    for (const std::string& part : parts) {
      auto element = TextConverter::parse<typename ListTraits<T>::Element>(part);
      if (!element) fail(all);
      list.push_back(std::move(*element));
    }
    *this = std::move(list);
  } else {
    if (parts.size() != 1) fail(all);
    auto parsed = TextConverter::parse<T>(parts.front());
    if (!parsed) fail(all);
    *this = std::move(*parsed);
  }
}

template <typename T>
std::string Setting<T>::to_text(const T& value) {
  if constexpr (ListTraits<T>::is_list) {
    std::string text;
    for (const auto& element : value)
      text += (text.empty() ? "" : ", ") + TextConverter::format<typename ListTraits<T>::Element>(element);
    return "[" + text + "]";
  } else {
    return TextConverter::format<T>(value);
  }
}

template class Setting<bool>;
template class Setting<int>;
template class Setting<double>;
template class Setting<std::string>;
template class Setting<std::vector<double>>;
template class Setting<std::vector<std::string>>;

}  // namespace autopanostitch
