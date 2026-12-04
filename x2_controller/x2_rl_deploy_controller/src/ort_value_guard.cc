#include "x2_rl_deploy_controller/ort_value_guard.h"

#include <sstream>

namespace
{
std::string ShapeText(const std::vector<int64_t> &shape)
{
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < shape.size(); ++i) out << (i ? "," : "") << shape[i];
  out << "]";
  return out.str();
}
}

bool ValidateActualFloatTensor(const Ort::Value &value, const std::vector<int64_t> &shape,
                               const std::string &label, std::string *error)
{
  auto fail = [&](const std::string &message) { if (error) *error = label + ": " + message; return false; };
  if (!value.IsTensor()) return fail("output is not a tensor");
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return fail("output dtype is not float32");
  const std::vector<int64_t> actual = info.GetShape();
  if (actual != shape) return fail("output shape " + ShapeText(actual) + " != expected " + ShapeText(shape));
  size_t expected_count = 1;
  for (const int64_t dimension : shape) {
    if (dimension < 0) return fail("expected shape is dynamic");
    expected_count *= static_cast<size_t>(dimension);
  }
  if (info.GetElementCount() != expected_count) return fail("output element count does not match expected shape");
  if (error) error->clear();
  return true;
}
