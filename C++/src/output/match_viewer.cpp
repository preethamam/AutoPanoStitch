#include "output/match_viewer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>

#include "output/panorama_annotator.h"
#include "output/picture_viewer.h"

namespace autopanostitch {

void MatchViewer::show_matches(const std::string& set, const std::vector<Image>& images,
                               const std::vector<ImagePair>& candidates, const std::vector<ImagePair>& links,
                               MessageLog& log) {
  std::vector<PictureViewer::Picture> pictures;
  for (const ImagePair& link : links) {
    const Image& first = images[static_cast<std::size_t>(link.i)];
    const Image& second = images[static_cast<std::size_t>(link.j)];
    const auto pair =
        std::ranges::find_if(candidates, [&](const ImagePair& p) { return p.i == link.i && p.j == link.j; });
    const std::string names = std::format("Images {} and {}", link.i + 1, link.j + 1);
    if (pair != candidates.end())
      pictures.push_back(
          {std::format("{}: {} matches", names, pair->matches.size()), draw_matches(first, second, pair->matches)});
    pictures.push_back(
        {std::format("{}: {} inliers", names, link.matches.size()), draw_matches(first, second, link.matches)});
  }
  PictureViewer::show("Matches of " + set, pictures, log);
}

void MatchViewer::show_graph(const std::string& set, const std::vector<ImagePair>& links, int image_count,
                             MessageLog& log) {
  PictureViewer::show(
      "Links of " + set,
      {{"Matches of images i (rows) and j (columns): blue few, red many", draw_table(links, image_count)},
       {"Linked images", draw_graph(links, image_count)}},
      log);
}

Raster MatchViewer::draw_matches(const Image& first, const Image& second, const std::vector<Match>& matches) {
  Raster picture{std::max(first.pixels.height(), second.pixels.height()), first.pixels.width() + second.pixels.width(),
                 3};
  for (int y = 0; y < first.pixels.height(); ++y)
    std::memcpy(picture.row(y), first.pixels.row(y), first.pixels.stride());
  for (int y = 0; y < second.pixels.height(); ++y)
    std::memcpy(picture.row(y) + first.pixels.stride(), second.pixels.row(y), second.pixels.stride());
  Painter painter{picture};
  const std::vector<Painter::Ink> colors = PanoramaAnnotator::bright_colors(matches.size());
  for (std::size_t k = 0; k < matches.size(); ++k) {
    const Keypoint& a = first.features.keypoints[matches[k].i];
    const Keypoint& b = second.features.keypoints[matches[k].j];
    painter.draw_line({{a.x, a.y}, {b.x + static_cast<float>(first.pixels.width()), b.y}}, 1, colors[k]);
  }
  return picture;
}

Painter::Ink MatchViewer::heat(double value) {
  const auto part = [&](double center) {
    return static_cast<std::uint8_t>(255 * std::clamp(1.5 - std::abs(4 * value - center), 0.0, 1.0));
  };
  return {part(3), part(2), part(1)};
}

Raster MatchViewer::draw_table(const std::vector<ImagePair>& links, int image_count) {
  const int cell = std::clamp(900 / std::max(image_count, 1), 12, 40);
  const int border = 2 * cell;
  const int side = image_count * cell + border;
  Raster picture{side, side, 3};
  Painter painter{picture};
  painter.fill(0, 0, side, side, Painter::white);
  painter.fill(border, border, side - border, side - border, heat(0));
  std::size_t most = 1;
  for (const ImagePair& link : links) most = std::max(most, link.matches.size());
  for (const ImagePair& link : links) {
    const Painter::Ink ink = heat(static_cast<double>(link.matches.size()) / static_cast<double>(most));
    painter.fill(border + link.j * cell, border + link.i * cell, cell, cell, ink);
    painter.fill(border + link.i * cell, border + link.j * cell, cell, cell, ink);
  }
  for (int i = 0; i < image_count; ++i) {
    painter.draw_number(std::to_string(i + 1), {0, border + i * cell}, 0.8 * cell, {0, 0, 0}, Painter::white);
    painter.draw_number(std::to_string(i + 1), {border + i * cell, 0.5 * cell}, 0.6 * cell, {0, 0, 0}, Painter::white);
  }
  return picture;
}

Raster MatchViewer::draw_graph(const std::vector<ImagePair>& links, int image_count) {
  constexpr int side = 1000;
  constexpr double font = 18;
  Raster picture{side, side, 3};
  Painter painter{picture};
  painter.fill(0, 0, side, side, Painter::white);
  const auto place = [&](int image) -> Vector2 {
    const double angle = 2 * std::numbers::pi * image / std::max(image_count, 1) - std::numbers::pi / 2;
    return Vector2{std::cos(angle), std::sin(angle)} * 0.44 * side + Vector2::Constant(0.5 * side);
  };
  for (const ImagePair& link : links) painter.draw_line({place(link.i), place(link.j)}, 1.5, {60, 110, 180});
  for (int i = 0; i < image_count; ++i)
    painter.draw_number(std::to_string(i + 1), place(i) - Vector2::Constant(0.6 * font), font, Painter::white,
                        Painter::red);
  return picture;
}

}  // namespace autopanostitch
