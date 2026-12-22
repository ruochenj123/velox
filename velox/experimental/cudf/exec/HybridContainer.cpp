/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "velox/experimental/cudf/exec/HybridContainer.h"

#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::exec {
namespace {

template <TypeKind Kind>
int32_t kindSize() {
  return sizeof(typename KindToFlatVector<Kind>::HashRowType);
}

// Same as RowContainer.cpp's file-local typeKindSize().
int32_t typeKindSize(TypeKind kind) {
  if (kind == TypeKind::UNKNOWN) {
    return sizeof(UnknownValue);
  }
  return VELOX_DYNAMIC_TYPE_DISPATCH(kindSize, kind);
}

// 2026-09-22: typed gather for flattening a DICTIONARY view over a FLAT base.
// BaseVector::flattenVector goes through the generic per-row copy path, which
// cost ~10 ns per cell when a selective filter's output (thousands of small
// dictionary views per column) is retained; a direct gather is ~1 ns per cell.
// Strings copy the StringViews only and share the base's character buffers.
// Returns nullptr when the shape is not handled (caller falls back).
template <typename T>
VectorPtr gatherFlatDictionary(
    const BaseVector& dict,
    const std::shared_ptr<BaseVector>& base) {
  const vector_size_t n = dict.size();
  auto* pool = base->pool();
  auto out = BaseVector::create<FlatVector<T>>(base->type(), n, pool);
  const auto* idx = dict.wrapInfo()->as<vector_size_t>();
  const auto* baseFlat = base->as<FlatVector<T>>();
  const T* in = baseFlat->rawValues();
  T* dst = out->mutableRawValues();
  const bool anyNulls = dict.mayHaveNulls() || base->mayHaveNulls();
  if (!anyNulls) {
    for (vector_size_t i = 0; i < n; ++i) {
      dst[i] = in[idx[i]];
    }
  } else {
    DecodedVector decoded(dict);
    for (vector_size_t i = 0; i < n; ++i) {
      if (decoded.isNullAt(i)) {
        out->setNull(i, true);
      } else {
        dst[i] = in[idx[i]];
      }
    }
  }
  if constexpr (std::is_same_v<T, StringView>) {
    out->acquireSharedStringBuffers(base.get());
  }
  return out;
}

VectorPtr fastFlattenDictionary(const VectorPtr& v) {
  if (v == nullptr || v->encoding() != VectorEncoding::Simple::DICTIONARY) {
    return nullptr;
  }
  auto base = BaseVector::loadedVectorShared(v->valueVector());
  if (base == nullptr || base->encoding() != VectorEncoding::Simple::FLAT) {
    return nullptr;
  }
  switch (base->typeKind()) {
    case TypeKind::BIGINT:
      return gatherFlatDictionary<int64_t>(*v, base);
    case TypeKind::INTEGER:
      return gatherFlatDictionary<int32_t>(*v, base);
    case TypeKind::SMALLINT:
      return gatherFlatDictionary<int16_t>(*v, base);
    case TypeKind::TINYINT:
      return gatherFlatDictionary<int8_t>(*v, base);
    case TypeKind::DOUBLE:
      return gatherFlatDictionary<double>(*v, base);
    case TypeKind::REAL:
      return gatherFlatDictionary<float>(*v, base);
    case TypeKind::TIMESTAMP:
      return gatherFlatDictionary<Timestamp>(*v, base);
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
      return gatherFlatDictionary<StringView>(*v, base);
    default:
      return nullptr;
  }
}

} // namespace

HybridContainer::HybridContainer(
    const std::vector<TypePtr>& keyTypes,
    const std::vector<TypePtr>& payloadTypes,
    RowContainer* rows)
    : keyTypes_(keyTypes),
      payloadTypes_(payloadTypes),
      numKeys_(keyTypes_.size()),
      keys_(rows) {
  // For N-way late-m, payloadTypes can be empty - we only store keys and refs
  // VELOX_CHECK(!payloadTypes_.empty());
  rowIdColumnOffset_ = keys_->columnAt(keyTypes.size()).offset();
  isNullable_.resize(payloadTypes_.size(), false);
  types_.reserve(keyTypes_.size() + payloadTypes_.size());
  for (const auto& type : keyTypes_)
    types_.push_back(type);
  for (const auto& type : payloadTypes_)
    types_.push_back(type);
  payloadFlatBytesSum_.resize(payloadTypes_.size(), 0);
}
HybridContainer::~HybridContainer() {
  clear();
}

void HybridContainer::addPayload(RowVectorPtr input) {
  VELOX_CHECK_EQ(input->childrenSize(), payloadTypes_.size());

  // Flatten dictionary-encoded payload children. A dictionary view (e.g. a
  // Filter's output) pins its full base vector for the container's
  // lifetime; for selective filters that retains far more memory than the
  // surviving rows, and extraction pays the indirection (TPC-H Q12: 19K
  // ~49-row views pinned 3.6GB of scan batches). Flattening copies the
  // survivors only. Flat children pass through zero-copy and constants
  // stay constant, so unfiltered inputs are unaffected. This mutates only
  // this container's wrapper RowVector (wrapColumns), not the upstream
  // vector the children came from.
  for (int32_t i = 0; i < input->childrenSize(); ++i) {
    auto& child = input->childAt(i);
    if (child->encoding() == VectorEncoding::Simple::DICTIONARY) {
      // 2026-09-22: typed gather (see fastFlattenDictionary); generic
      // flatten only for shapes it does not cover.
      if (auto flat = fastFlattenDictionary(child)) {
        child = std::move(flat);
      } else {
        BaseVector::flattenVector(child);
      }
    }
  }

  totalRows_ += input->size();
  totalBatches_++;

  for (int32_t i = 0; i < payloadTypes_.size(); ++i) {
    isNullable_[i] |= input->childAt(i)->mayHaveNulls();
    payloadFlatBytesSum_[i] += input->childAt(i)->estimateFlatSize();
  }

  // In scattered mode, decode payload columns upfront for efficient
  // extraction. DecodedVector handles lazy loading and any encoding
  // (dictionary, constant, etc.) and provides efficient valueAt<T>() access.
  if (scatteredModeEnabled_) {
    std::vector<std::unique_ptr<DecodedVector>> decodedCols;
    decodedCols.reserve(payloadTypes_.size());
    for (int32_t i = 0; i < payloadTypes_.size(); ++i) {
      auto decoded = std::make_unique<DecodedVector>();
      // decode() loads lazy vectors and handles dictionary/constant encodings
      decoded->decode(*input->childAt(i));
      decodedCols.push_back(std::move(decoded));
    }
    decodedPayloads_.push_back(std::move(decodedCols));
  }

  // Keep the input to maintain lifecycle of underlying data
  owningInputs_.emplace_back(std::move(input));
}

void HybridContainer::clear() {
  owningInputs_.clear();
  decodedPayloads_.clear();
  isNullable_.resize(payloadTypes_.size(), false);
  totalRows_ = 0;
  totalBatches_ = 0;
  std::fill(payloadFlatBytesSum_.begin(), payloadFlatBytesSum_.end(), 0);
  // Clear key
  keys_->clear();
}

std::optional<int64_t> HybridContainer::estimateRowSize() const {
  if (totalRows_ == 0) {
    return std::nullopt;
  }

  const auto keyRowSize = keys_->estimateRowSize();
  if (!keyRowSize.has_value()) {
    return std::nullopt;
  }

  int64_t estimatedSize = keyRowSize.value();

  // Estimate payload size per row
  int64_t totalPayloadBytes = 0;
  for (const auto& payloadColumnBytes : payloadFlatBytesSum_) {
    totalPayloadBytes += payloadColumnBytes;
  }

  if (totalPayloadBytes > 0) {
    estimatedSize += totalPayloadBytes / totalRows_;
  }

  return estimatedSize;
}

int32_t HybridContainer::estimateVariableSizeAt(
    const char* row,
    column_index_t column) const {
  if (column < numKeys_)
    return keys_->variableSizeAt(row, column);
  int32_t estimateSize =
      payloadFlatBytesSum_[column - numKeys_] / totalRows_ + 1;
  return estimateSize;
}

std::vector<TypePtr> HybridContainer::columnTypes() const {
  return types_;
}

int32_t HybridContainer::fixedSizeAt(column_index_t column) const {
  return typeKindSize(types_[column]->kind());
}

} // namespace facebook::velox::exec
