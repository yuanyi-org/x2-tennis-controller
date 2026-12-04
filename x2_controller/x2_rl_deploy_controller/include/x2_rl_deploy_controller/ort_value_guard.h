#pragma once

#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

/// Validate an actual ORT output value before any GetTensorData<T>() access.  Graph-declared
/// signatures are not sufficient: this checks the value returned by the current Run call.
bool ValidateActualFloatTensor(const Ort::Value &value, const std::vector<int64_t> &shape,
                               const std::string &label, std::string *error);
