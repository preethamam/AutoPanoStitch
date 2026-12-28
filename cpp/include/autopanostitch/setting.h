#pragma once

#include <concepts>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace autopanostitch {

/// A wrong setting: the message names the setting and the allowed values.
class SettingsError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

/// Part of a setting that does not depend on its type: its key and its value as text.
class AnySetting {
 public:
  virtual ~AnySetting() = default;

  /// @return Key in the settings file and on the command line, for example "maxRatio".
  [[nodiscard]] const std::string& key() const noexcept { return key_; }

  /// @return Description of the allowed values for error messages.
  [[nodiscard]] const std::string& allowed() const noexcept { return allowed_; }

  /// Assign a value from a file or the command line; lists have several parts.
  /// @param parts One text, or the entries of a list.
  virtual void assign_text(const std::vector<std::string>& parts) = 0;

  /// @return The value as text, as it could stand in the settings file.
  [[nodiscard]] virtual std::string text() const = 0;

 protected:
  /// For the derived class; see key() and allowed().
  AnySetting(std::string key, std::string allowed) : key_{std::move(key)}, allowed_{std::move(allowed)} {}
  AnySetting(const AnySetting&) = default;
  AnySetting(AnySetting&&) = default;
  AnySetting& operator=(const AnySetting&) = default;
  AnySetting& operator=(AnySetting&&) = default;

  /// Throw a SettingsError about a wrong value.
  /// @param wrong_value The value as text.
  [[noreturn]] void fail(const std::string& wrong_value) const;

 private:
  std::string key_;
  std::string allowed_;
};

/// One checked value. It behaves like a variable of type T, but a wrong value throws a
/// SettingsError and leaves the old value unchanged.
///
/// T is bool, int, double, std::string, or a std::vector of double or std::string.
template <typename T>
class Setting final : public AnySetting {
 public:
  /// Returns whether a value is allowed; it may correct the value, for example its case.
  using Rule = std::function<bool(T&)>;

  /// @param key Key in the settings file.
  /// @param value Default value; it is not checked.
  /// @param allowed Description of the allowed values.
  /// @param rule Check of new values.
  Setting(std::string key, T value, std::string allowed, Rule rule)
      : AnySetting{std::move(key), std::move(allowed)}, rule_{std::move(rule)}, value_{std::move(value)} {}

  /// Assign a value. Throws a SettingsError if it is not allowed.
  /// @param value New value.
  /// @return This setting.
  Setting& operator=(T value) {
    T checked = std::move(value);
    if (T original = checked; !rule_(checked)) fail(to_text(original));
    value_ = std::move(checked);
    return *this;
  }

  /// @return The current value.
  [[nodiscard]] const T& value() const noexcept { return value_; }
  /// The same, so that a setting can be used like a variable.
  operator const T&() const noexcept { return value_; }  // NOLINT: reads like a variable

  void assign_text(const std::vector<std::string>& parts) override;
  [[nodiscard]] std::string text() const override { return to_text(value_); }

 private:
  /// A value as it stands in the settings file.
  /// @param value Value to write.
  /// @return The text; a list is in square brackets, separated by commas.
  [[nodiscard]] static std::string to_text(const T& value);

  Rule rule_;
  T value_;
};

extern template class Setting<bool>;
extern template class Setting<int>;
extern template class Setting<double>;
extern template class Setting<std::string>;
extern template class Setting<std::vector<double>>;
extern template class Setting<std::vector<std::string>>;

}  // namespace autopanostitch
