// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "lib/jxl/modular/encoding/enc_debug_tree.h"

#include <array>
#include <cstddef>
#include <cinttypes>  // PRId64
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "lib/jxl/base/common.h"
#include "lib/jxl/base/printf_macros.h"
#include "lib/jxl/modular/encoding/context_predict.h"
#include "lib/jxl/modular/encoding/dec_ma.h"
#include "lib/jxl/modular/options.h"

namespace jxl {

std::array<uint8_t, 3> PredictorColor(Predictor p) {
  switch (p) {
    case Predictor::Zero:
      return {{0, 0, 0}};
    case Predictor::Left:
      return {{255, 0, 0}};
    case Predictor::Top:
      return {{0, 200, 200}};
    case Predictor::TopLeft:
      return {{0, 128, 255}};
    case Predictor::TopRight:
      return {{0, 255, 128}};
    case Predictor::Average0:
      return {{255, 200, 128}};
    case Predictor::Average1:
      return {{200, 0, 200}};
    case Predictor::Average2:
      return {{0, 180, 255}};
    case Predictor::Average3:
      return {{0, 255, 180}};
    case Predictor::Average4:
      return {{127, 127, 255}};
    case Predictor::Select:
      return {{255, 200, 200}};
    case Predictor::Gradient:
      return {{100, 130, 150}};
    case Predictor::Weighted:
      return {{100, 70, 50}};
    case Predictor::LeftLeft:
      return {{255, 150, 150}};
    default:
      return {{255, 255, 255}};
  }
}

std::array<int, 3> ContextColor(int ctx) {
  static constexpr std::array<std::array<float, 3>, 8> stops = {{
      {{0, 0, 0}},       {{255, 0, 0}},     {{255, 255, 0}},
      {{200, 255, 255}}, {{255, 200, 255}}, {{100, 100, 255}},
      {{150, 150, 150}}, {{0, 0, 0}},
  }};
  size_t i = ctx / 8;
  float f = ctx / 8.0f - i;
  if (i >= stops.size() - 1) i = stops.size() - 2;
  return {{static_cast<int>(stops[i][0] * (1.0 - f) + stops[i + 1][0] * f),
           static_cast<int>(stops[i][1] * (1.0 - f) + stops[i + 1][1] * f),
           static_cast<int>(stops[i][2] * (1.0 - f) + stops[i + 1][2] * f)}};
}

namespace {
const char *PredictorName(Predictor p) {
  switch (p) {
    case Predictor::Zero:
      return "Zero";
    case Predictor::Left:
      return "West";
    case Predictor::Top:
      return "North";
    case Predictor::Average0:
      return "AvgW+N";
    case Predictor::Average1:
      return "AvgW+NW";
    case Predictor::Average2:
      return "AvgN+NW";
    case Predictor::Average3:
      return "AvgN+NE";
    case Predictor::Average4:
      return "AvgAll";
    case Predictor::Select:
      return "Select";
    case Predictor::Gradient:
      return "Gradient";
    case Predictor::Weighted:
      return "Weighted";
    case Predictor::TopLeft:
      return "NW";
    case Predictor::TopRight:
      return "NE";
    case Predictor::LeftLeft:
      return "WW";
    default:
      return "INVALID";
  };
}

std::string PropertyName(size_t i) {
  static_assert(kNumNonrefProperties == 16, "Update this function");
  switch (i) {
    case 0:
      return "c";
    case 1:
      return "g";
    case 2:
      return "y";
    case 3:
      return "x";
    case 4:
      return "|N|";
    case 5:
      return "|W|";
    case 6:
      return "N";
    case 7:
      return "W";
    case 8:
      return "W-WW-NW+NWW";
    case 9:
      return "W+N-NW";
    case 10:
      return "W-NW";
    case 11:
      return "NW-N";
    case 12:
      return "N-NE";
    case 13:
      return "N-NN";
    case 14:
      return "W-WW";
    case 15:
      return "max_error";
    default:
      return "ch[" + ToString(15 - static_cast<int>(i)) + "]";
  }
}

}  // namespace

void PrintTree(const Tree &tree, const std::string &path) {
  FILE *f = fopen((path + ".dot").c_str(), "w");
  if (f == nullptr) return;
  fprintf(f, "digraph{\n");
  for (size_t cur = 0; cur < tree.size(); cur++) {
    if (tree[cur].property < 0) {
      const auto predictor_color = PredictorColor(tree[cur].predictor);
      const auto context_color = ContextColor(tree[cur].lchild);
      fprintf(f, "n%05" PRIuS " [label=\"%s", cur,
              PredictorName(tree[cur].predictor));
      if (tree[cur].predictor_offset != 0 || tree[cur].multiplier != 1) {
        fprintf(f, "%+" PRId64 " (x%u)", tree[cur].predictor_offset,
                tree[cur].multiplier);
      }
      fprintf(f,
              "\",style=\"filled\",penwidth=4,"
              "fillcolor=\"#%02X%02X%02X\",color=\"#%02X%02X%02X\","
              "fontcolor=\"%s\"];\n",
              predictor_color[0], predictor_color[1], predictor_color[2],
              context_color[0], context_color[1], context_color[2],
              tree[cur].predictor == Predictor::Zero ? "#FFFFFF" : "#000000");
    } else {
      fprintf(f, "n%05" PRIuS " [label=\"%s > %d\",shape=\"diamond\"];\n",
              cur, PropertyName(tree[cur].property).c_str(), tree[cur].splitval);
      fprintf(f, "n%05" PRIuS " -> n%05d [label=\"yes\"];\n", cur,
              tree[cur].lchild);
      fprintf(f, "n%05" PRIuS " -> n%05d [label=\"no\"];\n", cur,
              tree[cur].rchild);
    }
  }
  fprintf(f, "}\n");
  fclose(f);
#if JXL_ENABLE_DOT
  system(("dot " + path + ".dot -T svg -o " + path + ".svg").c_str());
#endif
}

}  // namespace jxl
