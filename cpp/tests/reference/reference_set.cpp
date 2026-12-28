#include "reference_set.h"

#include <matio.h>

#include <memory>
#include <stdexcept>

namespace autopanostitch {
namespace {

/// A variable of a MAT file, or a field of one.
class Variable {
 public:
  /// The data must exist as long as this object.
  /// @param data Variable of the library matio.
  explicit Variable(const matvar_t* data) : data_{data} {}

  /// @return Number of elements.
  [[nodiscard]] std::size_t count() const {
    std::size_t result = 1;
    for (int d = 0; d < data_->rank; ++d) result *= data_->dims[d];
    return result;
  }
  /// Length of one dimension.
  /// @param dimension Dimension from 0.
  /// @return The length; 1 for dimensions that are not there.
  [[nodiscard]] std::size_t size(int dimension) const { return dimension < data_->rank ? data_->dims[dimension] : 1; }

  /// Field of one element of a struct array.
  /// @param name Name of the field.
  /// @param element Position in the array.
  /// @return The field. A missing one throws an error.
  [[nodiscard]] Variable field(const char* name, std::size_t element = 0) const {
    const matvar_t* found = Mat_VarGetStructFieldByName(data_, name, element);
    if (found == nullptr) throw std::runtime_error(std::string{"Missing field: "} + name);
    return Variable{found};
  }
  /// Whether a struct array has a field.
  /// @param name Name of the field.
  /// @return true: it exists.
  [[nodiscard]] bool has(const char* name) const { return Mat_VarGetStructFieldByName(data_, name, 0) != nullptr; }

  /// @return The value as text.
  [[nodiscard]] std::string text() const {
    std::string result;
    for (std::size_t k = 0; k < count(); ++k)
      result += data_->data_size == 1 ? static_cast<const char*>(data_->data)[k]
                                      : static_cast<char>(static_cast<const std::uint16_t*>(data_->data)[k]);
    return result;
  }

  /// @return All numbers, column by column, whatever their class is.
  template <typename T = double>
  [[nodiscard]] std::vector<T> numbers() const {
    switch (data_->class_type) {
      case MAT_C_DOUBLE:
        return convert<double, T>();
      case MAT_C_SINGLE:
        return convert<float, T>();
      case MAT_C_UINT8:
        return convert<std::uint8_t, T>();
      case MAT_C_UINT32:
        return convert<std::uint32_t, T>();
      case MAT_C_EMPTY:
        return {};
      default:
        throw std::runtime_error("Unexpected class of numbers.");
    }
  }
  /// @return The first number.
  [[nodiscard]] double number() const { return numbers().at(0); }
  /// A 3-by-3 matrix.
  /// @param at Position in a list of matrices.
  /// @return The matrix.
  [[nodiscard]] Matrix3 matrix(std::size_t at = 0) const {
    const std::vector<double> values = numbers();
    return Eigen::Map<const Matrix3>{values.data() + 9 * at};
  }
  /// An image; MATLAB stores it column by column and one channel after another.
  /// @return The image.
  [[nodiscard]] Raster raster() const {
    const auto h = size(0);
    const auto w = size(1);
    const auto c = size(2);
    const auto* from = static_cast<const std::uint8_t*>(data_->data);
    Raster result{static_cast<int>(h), static_cast<int>(w), static_cast<int>(c)};
    for (std::size_t y = 0; y < h; ++y)
      for (std::size_t x = 0; x < w; ++x)
        for (std::size_t k = 0; k < c; ++k) result.row(static_cast<int>(y))[x * c + k] = from[y + h * (x + w * k)];
    return result;
  }

 private:
  /// Change the type of the numbers.
  /// @return All numbers, column by column.
  template <typename From, typename To>
  [[nodiscard]] std::vector<To> convert() const {
    const auto* from = static_cast<const From*>(data_->data);
    std::vector<To> result(count());
    for (std::size_t k = 0; k < result.size(); ++k) result[k] = static_cast<To>(from[k]);
    return result;
  }

  const matvar_t* data_;
};

/// MATLAB counts pixels from 1.
/// @param homography Homography between pixels that start at 1.
/// @return The same homography between pixels that start at 0.
Matrix3 from_zero(const Matrix3& homography) {
  Matrix3 shift = Matrix3::Identity();
  shift(0, 2) = shift(1, 2) = 1;
  Matrix3 back = Matrix3::Identity();
  back(0, 2) = back(1, 2) = -1;
  return back * homography * shift;
}

/// Image pairs from a struct array of MATLAB.
/// @param list The struct array.
/// @return The pairs with indices from 0.
std::vector<ImagePair> pairs_of(const Variable& list) {
  std::vector<ImagePair> pairs;
  for (std::size_t p = 0; p < list.count(); ++p) {
    ImagePair& pair = pairs.emplace_back();
    pair.i = static_cast<int>(list.field("i", p).number()) - 1;
    pair.j = static_cast<int>(list.field("j", p).number()) - 1;
    const std::vector<double> matches = list.field("matches", p).numbers();
    const std::size_t count = matches.size() / 2;
    for (std::size_t k = 0; k < count; ++k)
      pair.matches.push_back(
          {static_cast<std::uint32_t>(matches[k]) - 1, static_cast<std::uint32_t>(matches[count + k]) - 1});
    if (list.has("H")) pair.homography = from_zero(list.field("H", p).matrix());
  }
  return pairs;
}

/// Panoramas from a struct array of MATLAB.
/// @param list The struct array.
/// @return The panoramas with indices and pixels from 0.
std::vector<Panorama> panoramas_of(const Variable& list) {
  std::vector<Panorama> panoramas;
  for (std::size_t p = 0; p < list.count(); ++p) {
    Panorama& panorama = panoramas.emplace_back();
    panorama.number = static_cast<int>(list.field("number", p).number()) - 1;
    panorama.reference = static_cast<int>(list.field("reference", p).number()) - 1;
    for (const double image : list.field("images", p).numbers()) panorama.images.push_back(static_cast<int>(image) - 1);
    const Variable cameras = list.field("cameras", p);
    for (std::size_t k = 0; k < cameras.count(); ++k) {
      Camera& camera = panorama.cameras.emplace_back();
      camera.intrinsics = cameras.field("K", k).matrix();
      camera.intrinsics(0, 2) -= 1;
      camera.intrinsics(1, 2) -= 1;
      camera.rotation = cameras.field("R", k).matrix();
      if (cameras.field("isPlanar", k).number() == 0) continue;
      camera.plane_homography = from_zero(cameras.field("H2refined", k).matrix());
      camera.flat_motion = cameras.field("flatMotion", k).text();
    }
  }
  return panoramas;
}

}  // namespace

ReferenceSet ReferenceSet::read(const std::string& file) {
  const std::unique_ptr<mat_t, decltype(&Mat_Close)> mat{Mat_Open(file.c_str(), MAT_ACC_RDONLY), &Mat_Close};
  if (!mat) throw std::runtime_error("Cannot read " + file);
  using Owner = std::unique_ptr<matvar_t, decltype(&Mat_VarFree)>;
  const auto load = [&](const char* name) {
    Owner variable{Mat_VarRead(mat.get(), name), &Mat_VarFree};
    if (!variable) throw std::runtime_error(std::string{"Missing variable: "} + name);
    return variable;
  };
  ReferenceSet set;
  const Owner images = load("images");
  const Variable list{images.get()};
  for (std::size_t k = 0; k < list.count(); ++k) {
    Image& image = set.images.emplace_back();
    image.name = list.field("name", k).text();
    image.pixels = list.field("image", k).raster();
    const std::vector<double> points = list.field("keypoints", k).numbers();
    const std::size_t count = points.size() / 2;
    for (std::size_t n = 0; n < count; ++n)
      image.features.keypoints.push_back(
          {static_cast<float>(points[n] - 1), static_cast<float>(points[count + n] - 1)});
    const Variable descriptors = list.field("descriptors", k);
    const auto length = static_cast<std::size_t>(descriptors.size(1));
    const std::vector<float> numbers = descriptors.numbers<float>();
    image.features.descriptors.length = static_cast<int>(length);
    image.features.descriptors.numbers.resize(numbers.size());
    for (std::size_t n = 0; n < descriptors.size(0); ++n)
      for (std::size_t d = 0; d < length; ++d)
        image.features.descriptors.numbers[n * length + d] = numbers[n + d * descriptors.size(0)];
  }
  set.pairs = pairs_of(Variable{load("pairs").get()});
  set.links = pairs_of(Variable{load("links").get()});
  for (const double number : Variable{load("components").get()}.numbers())
    set.components.push_back(static_cast<int>(number) - 1);
  set.adjusted = panoramas_of(Variable{load("adjusted").get()});
  set.straight = panoramas_of(Variable{load("straight").get()});
  const Owner rendered = load("rendered");
  const Variable results{rendered.get()};
  for (std::size_t p = 0; p < results.count(); ++p) {
    const Variable canvas = results.field("canvas", p);
    const std::vector<double> size = canvas.field("size").numbers();
    set.rendered.push_back({results.field("projection", p).text(), static_cast<int>(size[0]), static_cast<int>(size[1]),
                            canvas.field("origin").numbers(), canvas.field("scale").numbers(),
                            results.field("gains", p).numbers(), results.field("panorama", p).raster()});
  }
  return set;
}

}  // namespace autopanostitch
