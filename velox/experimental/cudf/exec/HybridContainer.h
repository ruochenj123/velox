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
#pragma once

// HybridRowId / HybridContainer: host-side payload store of the row-native
// GPU operators (late materialization). Moved out of velox/exec/RowContainer.h
// (2026-12-22 rebase onto upstream 55422f2ed) so upstream's RowContainer stays
// unmodified; only RowContainer's public API is used.

#include <atomic>
#include <exception>
#include <thread>

#include "velox/exec/RowContainer.h"

namespace facebook::velox::exec {

/// Hybrid container

/// Row identifier for hybrid join mode.
/// In coalesced mode: rowId_ is a global row index (0 to totalRows-1).
/// In scattered mode: rowId_ encodes (batchId << 32 | rowInBatch).
struct HybridRowId {
  uint8_t containerId_;
  uint64_t rowId_;

  // Constants for scattered mode encoding
  static constexpr int kBatchIdBits = 24;
  static constexpr int kRowInBatchBits = 32;
  static constexpr uint64_t kRowInBatchMask = (1ULL << kRowInBatchBits) - 1;
  static constexpr uint64_t kBatchIdMask = ((1ULL << kBatchIdBits) - 1)
      << kRowInBatchBits;

  // Encode batchId and rowInBatch for scattered mode
  static uint64_t encodeScattered(uint32_t batchId, uint32_t rowInBatch) {
    return (static_cast<uint64_t>(batchId) << kRowInBatchBits) | rowInBatch;
  }

  // Decode batchId from rowId_ (scattered mode)
  uint32_t batchId() const {
    return static_cast<uint32_t>((rowId_ & kBatchIdMask) >> kRowInBatchBits);
  }

  // Decode rowInBatch from rowId_ (scattered mode)
  uint32_t rowInBatch() const {
    return static_cast<uint32_t>(rowId_ & kRowInBatchMask);
  }

  // For coalesced mode, rowId_ is the global row index
  uint64_t globalRowId() const {
    return rowId_;
  }
};

// Forward declarations for late materialization

// Phase-2 defensive helper: late-m payload storage can retain dictionary/lazy
// encoded children (peer-driver containers that were never coalesced, probe
// outputs stored as-is). Extraction paths require FLAT. Flatten in place on
// demand; no-op when already flat. TODO(reorg): flatten at STORE time instead.
inline void ensureFlatChild(RowVector* batch, int32_t columnIndex) {
  auto& child = batch->childAt(columnIndex);
  if (child->encoding() != VectorEncoding::Simple::FLAT) {
    BaseVector::flattenVector(child);
  }
}

class HybridContainer;

// Releaser that keeps a coalesced payload string buffer alive for the
// lifetime of a BufferView acquired into an extraction result vector. The
// view's reported size is the number of body bytes the result batch actually
// references, so byte-based flow control (e.g. LocalExchangeQueue weights
// computed from BaseVector::retainedSize()) sees the amortized per-batch
// footprint instead of the full shared buffer capacity.
struct HybridPayloadBufferReleaser {
  BufferPtr buffer;
  void addRef() const {}
  void release() const {}
};

class HybridContainer {
 public:
  HybridContainer(
      const std::vector<TypePtr>& keyTypes,
      const std::vector<TypePtr>& payloadTypes,
      RowContainer* rows);
  ~HybridContainer();

  std::optional<int64_t> estimateRowSize() const;
  int32_t fixedSizeAt(column_index_t column) const;
  int32_t estimateVariableSizeAt(const char* row, column_index_t column) const;
  void addPayload(RowVectorPtr input);
  void clear();
  std::vector<TypePtr> columnTypes() const;

  void extractNulls(
      const char* const* rows,
      int32_t numRows,
      int32_t columnIndex,
      const BufferPtr& result,
      std::vector<HybridRowId>& outputRowIds);

  void extractPayload(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize);
  // The function to get the stored RowIds from RowContainer to materialize
  // payload columns Separating it from materialization logic because in many
  // cases the same set of RowIds will be used to materialize multiple columns.
  void getRowIds(
      const char* const* rows,
      int32_t numRows,
      std::vector<HybridRowId>& outputRowIds) {
    getRowIdsInternal<false>(rows, {}, numRows, outputRowIds);
  }
  void getRowIds(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      std::vector<HybridRowId>& outputRowIds) {
    getRowIdsInternal<true>(rows, rowNumbers, rowNumbers.size(), outputRowIds);
  }
  void extractColumn(
      const char* const* rows,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize = false) {
    // keys
    if (isKey(columnIndex)) {
      keys_->extractColumn(rows, numRows, columnIndex, result, resultOffset);
    } else {
      // payloads
      // getRowIds should be called out of extracting projection columns
      VELOX_CHECK_EQ(
          numRows,
          outputRowIds.size(),
          "Number of rowIds is not equal to number of rows.");
      VELOX_CHECK_GT(payloadTypes_.size(), 0, "No payload columns stored.");
      extractPayload(
          rows,
          {},
          numRows,
          columnIndex - numKeys_,
          resultOffset,
          result,
          outputRowIds,
          exactSize);
    }
  };

  void extractColumn(
      const char* const* rows,
      int32_t numRows,
      int32_t columnIndex,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize = false) {
    extractColumn(
        rows, numRows, columnIndex, 0, result, outputRowIds, exactSize);
  };

  void extractColumn(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize = false) {
    // keys
    if (isKey(columnIndex)) {
      // exactSize was deprecated
      keys_->extractColumn(rows, rowNumbers, columnIndex, result, resultOffset);
    } else {
      // payloads
      // getRowIds should be called out of extracting projection columns
      VELOX_CHECK_EQ(
          rowNumbers.size(),
          outputRowIds.size(),
          "Number of rowIds is not equal to number of rows.");
      VELOX_CHECK_GT(payloadTypes_.size(), 0, "No payload columns stored.");
      extractPayload(
          rows,
          rowNumbers,
          rowNumbers.size(),
          columnIndex - numKeys_,
          resultOffset,
          result,
          outputRowIds,
          exactSize);
    }
  }
  bool isKey(int32_t columnIndex) const {
    return columnIndex < numKeys_;
  }

  // Returns true if payload column 'payloadColumn' may contain nulls in ANY
  // registered container. 'isNullable_' is per-container state, updated only
  // by this container's own addPayload() calls; after a multi-driver join
  // build merge, extraction runs through one container but pulls rows from
  // all registered containers. Dispatching the null/no-null extraction fast
  // path on the local flag alone silently drops null flags for rows owned by
  // sibling containers (a null VARCHAR extracts as "", making NULL keys
  // compare equal downstream). Multi-container paths must use this instead.
  bool anyContainerNullable(int32_t payloadColumn) const {
    if (isNullable_[payloadColumn]) {
      return true;
    }
    for (const auto& entry : allContainers_) {
      if (entry.second->isNullable_[payloadColumn]) {
        return true;
      }
    }
    return false;
  }

  int32_t numKeys() const {
    return numKeys_;
  }

  RowContainer* getKeys() const {
    return keys_;
  }

  uint32_t getNumRows() const {
    return totalRows_;
  }

  uint32_t getNumBatches() const {
    return totalBatches_;
  }

  void setId(uint8_t id) {
    id_ = id;
  }

  uint8_t getId() {
    return id_;
  }

  void setAllContainers(
      std::unordered_map<uint8_t, HybridContainer*>& hybridDataChannel) {
    allContainers_ = hybridDataChannel;
    maxContainerId_ = 0;
    for (const auto& [cid, _] : allContainers_) {
      maxContainerId_ = std::max<uint8_t>(maxContainerId_, cid);
    }
  }

  uint8_t getNumContainers() const {
    return allContainers_.size();
  }

  // Fast path check for single container - avoids sorting overhead.
  // In single container case, all rows come from the same container.
  bool isSingleContainer() const {
    return allContainers_.size() == 1;
  }

  /// Get all containers map (keyed by containerId/driverId).
  /// Used for looking up the correct container when extracting upstream refs.
  const std::unordered_map<uint8_t, HybridContainer*>& getAllContainers()
      const {
    return allContainers_;
  }

  // Controls whether to reorder rows by containerId during extraction.
  // Can be disabled for testing to get deterministic output order.
  void setReorderEnabled(bool enabled) {
    reorderEnabled_ = enabled;
  }

  bool isReorderEnabled() const {
    return reorderEnabled_;
  }

  // Controls whether scattered (non-coalesced) mode is used for payloads.
  // In scattered mode, batches are kept separate and row IDs encode (batchId,
  // rowInBatch).
  /// 2026-09-27: opt in to extractPayloadScatteredFast for single-container
  /// scattered extraction (the GPU boundary stores). Off by default, so the
  /// CPU hybrid paths keep their existing kernels.
  /// 2026-09-27: column-parallel coalesceBatches with n workers (1 = the
  /// sequential default).
  void setCoalesceThreads(int32_t n) {
    coalesceThreads_ = n;
  }

  void setFastScatteredExtraction(bool enabled) {
    fastScatteredExtraction_ = enabled;
  }

  void setScatteredModeEnabled(bool enabled) {
    scatteredModeEnabled_ = enabled;
  }

  bool isScatteredModeEnabled() const {
    return scatteredModeEnabled_;
  }

  // Returns whether sorting should be used for extraction.
  // Sorting is used when: reorder is enabled AND there are multiple
  // containers AND payload is coalesced. In scattered mode locality is
  // per batch, not per container, so container-major reorder costs an
  // O(n) permutation per output batch and buys nothing.
  bool shouldUseSorting() const {
    return reorderEnabled_ && !isSingleContainer() && !scatteredModeEnabled_;
  }

  /// Get hybridRowId from a row pointer
  uint64_t getHybridRowId(char* row) const {
    // RowContainer::valueAt is private upstream (2026-12): same unaligned load.
    return *reinterpret_cast<const uint64_t*>(row + rowIdColumnOffset_);
  }

  /// Check if payload batches have been coalesced
  bool isCoalesced() const {
    return owningInputs_.size() <= 1;
  }

  /// Get the coalesced batch (for payload extraction)
  RowVectorPtr getCoalescedBatch() const {
    VELOX_CHECK(isCoalesced(), "Must call coalesceBatches() first");
    if (owningInputs_.empty()) {
      return nullptr;
    }
    return owningInputs_[0];
  }

  /// Get payload types
  const std::vector<TypePtr>& payloadTypes() const {
    return payloadTypes_;
  }

  // Reorder rows and rowIds by containerId to improve locality for extraction.
  // Returns reordered rows, rowIds, and optionally rowNumbers when provided.
  struct SortedRows {
    std::vector<const char*> rows;
    std::vector<vector_size_t> rowNumbers;
    std::vector<HybridRowId> rowIds;
  };

  SortedRows sortByContainerId(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      const std::vector<HybridRowId>& outputRowIds) {
    const int size = outputRowIds.size();
    SortedRows out;
    out.rows.resize(size);
    out.rowIds.resize(size);
    if (!rowNumbers.empty()) {
      out.rowNumbers.resize(size);
    }

    // Build permutation by counting sort on containerId.
    std::vector<int32_t> count(maxContainerId_ + 1, 0);
    for (const auto& item : outputRowIds) {
      ++count[item.containerId_];
    }
    for (int i = 1; i <= maxContainerId_; ++i) {
      count[i] += count[i - 1];
    }
    std::vector<int32_t> perm(size);
    for (int i = size - 1; i >= 0; --i) {
      auto cid = outputRowIds[i].containerId_;
      auto pos = --count[cid];
      perm[pos] = i;
    }

    // Apply permutation.
    for (int outIdx = 0; outIdx < size; ++outIdx) {
      const int srcIdx = perm[outIdx];
      out.rowIds[outIdx] = outputRowIds[srcIdx];
      if (!out.rowNumbers.empty()) {
        out.rowNumbers[outIdx] = rowNumbers[srcIdx];
      }
      out.rows[outIdx] = rows[srcIdx];
    }

    return out;
  }

  // Coalesce all payload batches into a single batch to improve locality.
  void coalesceBatches() {
    // Skip if no payload columns defined.
    if (payloadTypes_.empty()) {
      return;
    }

    // RowContainer::pool() was removed upstream; its string allocator uses the
    // container's pool.
    auto* pool = keys_->stringAllocator().pool();
    const auto numPayloadCols = payloadTypes_.size();

    // Handle empty container: create an empty batch to maintain single-batch
    // invariant. This ensures getSingleContainerData() works even when no data
    // was added.
    if (owningInputs_.empty()) {
      std::vector<VectorPtr> emptyChildren;
      emptyChildren.reserve(numPayloadCols);
      std::vector<std::string> payloadNames;
      payloadNames.reserve(numPayloadCols);
      for (int32_t col = 0; col < numPayloadCols; ++col) {
        payloadNames.push_back(fmt::format("c{}", col));
        emptyChildren.push_back(BaseVector::create(payloadTypes_[col], 0, pool));
      }
      owningInputs_.push_back(std::make_shared<RowVector>(
          pool,
          ROW(std::move(payloadNames), std::vector<TypePtr>(payloadTypes_)),
          BufferPtr(nullptr),
          0,
          std::move(emptyChildren)));
      totalBatches_ = 1;
      return;
    }

    const auto totalRows = totalRows_;
    const auto numBatches = owningInputs_.size();

    std::vector<VectorPtr> newChildren;
    newChildren.reserve(numPayloadCols);
    std::vector<std::string> payloadNames;
    payloadNames.reserve(numPayloadCols);
    for (int32_t col = 0; col < numPayloadCols; ++col) {
      payloadNames.push_back(fmt::format("c{}", col));
    }
    // Merge column-at-a-time and release each source batch's column as soon
    // as it is copied: merged columns accumulate at the same rate source
    // columns are freed, so the transient peak stays near 1x payload plus
    // one in-flight column per worker. (Pre-allocating the whole merged
    // table before copying — the original scheme — holds sources and copies
    // simultaneously, ~2x payload transient; measured as the dominant
    // hybrid-sort finish cost.)
    // Columns are independent, and the owning operator thread is the only
    // one touching this container, so the per-column merge fans out over a
    // small thread pool: each worker claims a column, builds its merged
    // vector, and resets only childAt(col) of each batch — disjoint slots,
    // no shared mutable state. Full-batch release happens after the join.
    // Merge column-at-a-time and release each source batch's column slot as
    // soon as it is copied: merged columns accumulate at the same rate
    // source columns are freed, so the transient peak stays near 1x payload
    // plus the single column being built. (Pre-allocating the whole merged
    // table before copying holds sources and copies simultaneously — ~2x
    // payload transient, measured as the dominant hybrid-sort finish cost.
    // Parallelizing the per-column merges was evaluated and reverted: the
    // copy work moved off the operator thread but end-to-end wall time did
    // not improve, while concurrent in-flight columns pushed the transient
    // peak back toward 2x unless byte-capped — complexity without benefit.)
    // 2026-09-27: optional column-parallel merge (setCoalesceThreads, default
    // 1 = the sequential loop, unchanged for the CPU hybrid paths). Columns are
    // independent: each worker builds newChildren[col] and resets only
    // childAt(col) of each batch. Used by the GPU deferred sort/build stores,
    // whose coalesce is not hidden behind a long CPU-side phase.
    newChildren.resize(numPayloadCols);
    auto mergeColumn = [&](int32_t col) {
      // VARCHAR/VARBINARY: compact out-of-line string bodies into a single
      // buffer instead of merging via BaseVector::copy. copy()'s string path
      // shares the source string buffers, which would leave the merged child
      // holding one BufferPtr per input batch (thousands); the extraction
      // kernels then acquire those shared buffers into every output batch,
      // and O(batches) BufferPtr transfers per extraction call dominate.
      // With one compacted buffer, extraction acquires exactly one buffer
      // per call and copies only 16-byte views. The body copy here is a
      // one-time sequential pass over build rows (cheaper than the per
      // output-row random-offset copies it replaces).
      const auto kind = payloadTypes_[col]->kind();
      if (kind == TypeKind::VARCHAR || kind == TypeKind::VARBINARY) {
        // Pass 1: flatten sources and size the compacted body buffer.
        uint64_t bodyBytes = 0;
        for (auto& batch : owningInputs_) {
          ensureFlatChild(batch.get(), col);
          auto* src =
              batch->childAt(col)->asUnchecked<FlatVector<StringView>>();
          const auto* views = src->rawValues();
          const auto* nulls = src->rawNulls();
          const auto batchSize = batch->size();
          for (vector_size_t i = 0; i < batchSize; ++i) {
            if ((nulls == nullptr || !bits::isBitNull(nulls, i)) &&
                !views[i].isInline()) {
              bodyBytes += views[i].size();
            }
          }
        }
        auto merged = BaseVector::create(payloadTypes_[col], totalRows, pool);
        auto* mergedFlat = merged->asUnchecked<FlatVector<StringView>>();
        BufferPtr bodyBuffer;
        char* bodyData = nullptr;
        if (bodyBytes > 0) {
          bodyBuffer = AlignedBuffer::allocate<char>(bodyBytes, pool);
          bodyBuffer->setSize(bodyBytes);
          bodyData = bodyBuffer->asMutable<char>();
          mergedFlat->setStringBuffers({bodyBuffer});
        }
        // Pass 2: copy views (and bodies for out-of-line strings), then
        // release each source batch's column slot.
        auto* outViews = mergedFlat->mutableRawValues();
        uint64_t bodyOffset = 0;
        vector_size_t offset = 0;
        for (auto& batch : owningInputs_) {
          auto* src =
              batch->childAt(col)->asUnchecked<FlatVector<StringView>>();
          const auto* views = src->rawValues();
          const auto* nulls = src->rawNulls();
          const auto batchSize = batch->size();
          for (vector_size_t i = 0; i < batchSize; ++i) {
            const auto out = offset + i;
            if (nulls != nullptr && bits::isBitNull(nulls, i)) {
              mergedFlat->setNull(out, true);
              continue;
            }
            const auto& v = views[i];
            if (v.isInline()) {
              outViews[out] = v;
            } else {
              memcpy(bodyData + bodyOffset, v.data(), v.size());
              outViews[out] = StringView(bodyData + bodyOffset, v.size());
              bodyOffset += v.size();
            }
          }
          batch->childAt(col).reset();
          offset += batchSize;
        }
        newChildren[col] = std::move(merged);
        return;
      }
      newChildren[col] = BaseVector::create(payloadTypes_[col], totalRows, pool);
      auto& merged = newChildren[col];
      vector_size_t offset = 0;
      for (auto& batch : owningInputs_) {
        const auto batchSize = batch->size();
        merged->copy(batch->childAt(col).get(), offset, 0, batchSize);
        batch->childAt(col).reset();
        offset += batchSize;
      }
        };
    const int32_t nThreads =
        std::min<int32_t>(std::max<int32_t>(coalesceThreads_, 1), numPayloadCols);
    if (nThreads <= 1) {
      for (int32_t col = 0; col < numPayloadCols; ++col) {
        mergeColumn(col);
      }
    } else {
      std::atomic<int32_t> nextCol{0};
      std::vector<std::exception_ptr> errors(nThreads);
      std::vector<std::thread> workers;
      workers.reserve(nThreads);
      for (int32_t t = 0; t < nThreads; ++t) {
        workers.emplace_back([&, t]() {
          try {
            for (int32_t col = nextCol++; col < numPayloadCols;
                 col = nextCol++) {
              mergeColumn(col);
            }
          } catch (...) {
            errors[t] = std::current_exception();
          }
        });
      }
      for (auto& w : workers) {
        w.join();
      }
      for (auto& e : errors) {
        if (e) {
          std::rethrow_exception(e);
        }
      }
    }
    for (auto& batch : owningInputs_) {
      batch.reset();
    }

    // Rebuild owningInputs_ with a single RowVector.
    owningInputs_.clear();
    owningInputs_.push_back(std::make_shared<RowVector>(
        pool,
        ROW(std::move(payloadNames), std::vector<TypePtr>(payloadTypes_)),
        BufferPtr(nullptr),
        totalRows,
        std::move(newChildren)));

    totalBatches_ = 1;
  }

 private:
  // Get the single container's coalesced data (only valid when
  // isSingleContainer()). Validates that the single container is actually this
  // container.
  RowVector* getSingleContainerData() const {
    VELOX_DCHECK_EQ(allContainers_.size(), 1);
    VELOX_DCHECK_EQ(owningInputs_.size(), 1);
    VELOX_DCHECK_NOT_NULL(owningInputs_[0]);
    auto it = allContainers_.begin();
    // Validate that the single container is self
    VELOX_DCHECK_EQ(it->first, id_, "Single container ID mismatch with self ID");
    VELOX_DCHECK(it->second == this, "Single container is not self");
    return owningInputs_[0].get();
  }

  // Retain 'source''s (compacted) string buffers on behalf of 'result'
  // without copying bodies: one BufferView per source buffer, sized as the
  // bytes this extraction call actually references (honest amortized
  // accounting; see HybridPayloadBufferReleaser). All-inline batches need no
  // buffer at all.
  static void addSharedStringBufferViews(
      FlatVector<StringView>* result,
      const FlatVector<StringView>* source,
      uint64_t referencedBytes) {
    if (referencedBytes == 0) {
      return;
    }
    bool first = true;
    for (const auto& buffer : source->stringBuffers()) {
      if (first) {
        result->addStringBuffer(
            BufferView<HybridPayloadBufferReleaser>::create(
                buffer->as<uint8_t>(),
                std::min<uint64_t>(referencedBytes, buffer->size()),
                HybridPayloadBufferReleaser{buffer}));
        first = false;
      } else {
        // Defensive: coalesceBatches() compaction leaves at most one string
        // buffer; acquire any unexpected extras outright.
        result->addStringBuffer(buffer);
      }
    }
  }

  template <TypeKind Kind>
  void extractPayloadTyped(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize) {
    if (rowNumbers.size() > 0) {
      extractPayloadTypedInternal<Kind, true>(
          rows,
          rowNumbers,
          rowNumbers.size(),
          columnIndex,
          resultOffset,
          result,
          outputRowIds,
          exactSize);
    } else {
      extractPayloadTypedInternal<Kind, false>(
          rows,
          rowNumbers,
          numRows,
          columnIndex,
          resultOffset,
          result,
          outputRowIds,
          exactSize);
    }
  }

  template <TypeKind Kind, bool useRowNumbers>
  void extractPayloadTypedInternal(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds,
      bool exactSize) {
    result->resize(numRows + resultOffset);
    VELOX_CHECK_EQ(numRows, outputRowIds.size());
    VELOX_CHECK(Kind != TypeKind::ROW, "Currently do not support ROW");
    if (Kind == TypeKind::ARRAY || Kind == TypeKind::MAP) {
      extractPayloadComplex(
          numRows, columnIndex, resultOffset, result, outputRowIds);
      return;
    }
    VELOX_CHECK(Kind != TypeKind::ROW && Kind != TypeKind::MAP);
    using T = typename KindToFlatVector<Kind>::HashRowType;
    auto flatResult = result->as<FlatVector<T>>();

    // Scattered mode: payloads kept in separate batches
    if (scatteredModeEnabled_) {
      if (isSingleContainer()) {
        if (fastScatteredExtraction_) {
          extractPayloadScatteredFast<T, useRowNumbers>(
              rows, rowNumbers, numRows, columnIndex, resultOffset,
              flatResult, outputRowIds);
          return;
        }
        if (isNullable_[columnIndex]) {
          extractPayloadScatteredWithNulls<T, useRowNumbers>(
              rows, rowNumbers, numRows, columnIndex, resultOffset,
              flatResult, outputRowIds);
        } else {
          extractPayloadScatteredNoNulls<T, useRowNumbers>(
              rows, rowNumbers, numRows, columnIndex, resultOffset,
              flatResult, outputRowIds);
        }
      } else {
        // Multi-container scattered mode. Nullability must consider all
        // registered containers, not just this one (see
        // anyContainerNullable()).
        if (anyContainerNullable(columnIndex)) {
          extractPayloadScatteredWithNullsMulti<T, useRowNumbers>(
              rows, rowNumbers, numRows, columnIndex, resultOffset,
              flatResult, outputRowIds);
        } else {
          extractPayloadScatteredNoNullsMulti<T, useRowNumbers>(
              rows, rowNumbers, numRows, columnIndex, resultOffset,
              flatResult, outputRowIds);
        }
      }
      return;
    }

    // Fast path for single container (spilling, sort) - avoids map lookups
    if (isSingleContainer()) {
      if (isNullable_[columnIndex]) {
        extractPayloadWithNullsSingleContainer<T, useRowNumbers>(
            rows,
            rowNumbers,
            numRows,
            columnIndex,
            resultOffset,
            flatResult,
            outputRowIds);
      } else {
        extractPayloadNoNullsSingleContainer<T, useRowNumbers>(
            rows,
            rowNumbers,
            numRows,
            columnIndex,
            resultOffset,
            flatResult,
            outputRowIds);
      }
      return;
    }

    // Multi-container path (hash join after table merge). Nullability must
    // consider all registered containers, not just this one (see
    // anyContainerNullable()).
    if (anyContainerNullable(columnIndex)) {
      extractPayloadWithNulls<T, useRowNumbers>(
          rows,
          rowNumbers,
          numRows,
          columnIndex,
          resultOffset,
          flatResult,
          outputRowIds,
          exactSize);
    } else {
      extractPayloadNoNulls<T, useRowNumbers>(
          rows,
          rowNumbers,
          numRows,
          columnIndex,
          resultOffset,
          flatResult,
          outputRowIds,
          exactSize);
    }
  }

  void extractPayloadComplex(
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      const VectorPtr& result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    // Cache per-container child pointers; coalesced payload lives in
    // owningInputs_[0] for each container.
    std::vector<BaseVector*> sources(maxContainerId_ + 1, nullptr);
    for (const auto& entry : allContainers_) {
      // Skip containers with no data (e.g., drivers that received no input)
      if (entry.second->owningInputs_.empty()) {
        continue;
      }
      auto* child = entry.second->owningInputs_[0]->childAt(columnIndex).get();
      VELOX_CHECK_NOT_NULL(child);
      sources[entry.first] = child;
    }

    auto* rowIdPtr = outputRowIds.data();
    for (int i = 0; i < numRows; ++i) {
      const auto& rec = rowIdPtr[i];
      auto* source = sources[rec.containerId_];
      VELOX_DCHECK_NOT_NULL(source);
      auto resultIndex = resultOffset + i;
      if (source->isNullAt(rec.rowId_)) {
        result->setNull(resultIndex, true);
        continue;
      }
      result->setNull(resultIndex, false);
      result->copy(source, resultIndex, rec.rowId_, 1);
    }
  }

  // ========== Single-container fast path implementations ==========
  // These avoid map lookups and container ID checks in hot loops.
  // Uses 4-way unrolled prefetch for best performance.

  template <typename T, bool useRowNumbers>
  void extractPayloadWithNullsSingleContainer(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr& nullBuffer = result->mutableNulls(maxRows);
    auto nulls = nullBuffer->asMutable<uint64_t>();
    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Single container - direct access without map lookup
    ensureFlatChild(getSingleContainerData(), columnIndex);
    auto* flatChild = getSingleContainerData()
                          ->childAt(columnIndex)
                          ->template as<FlatVector<T>>();
    VELOX_CHECK_NOT_NULL(flatChild);
    const T* rawValues = flatChild->rawValues();
    const uint64_t* rawNulls = flatChild->rawNulls();
    // Strings are extracted as raw 16-byte views; out-of-line bodies stay
    // in the compacted source buffer, retained via a BufferView added after
    // the loops (sized by the bytes this call references).
    [[maybe_unused]] uint64_t stringRefBytes = 0;

    constexpr vector_size_t kPrefetchDist = 128;

    int32_t i = 0;

    // ---- Main loop: process 4 rows per iteration ----
    for (; i + 3 < numRows; i += 4) {
      // ---- Prefetch next 4 records at distance ----
      const int32_t p = i + kPrefetchDist;
      if (FOLLY_LIKELY(p + 3 < numRows)) {
        __builtin_prefetch(rawValues + rowIdPtr[p].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 1].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 2].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 3].rowId_, 0, 1);
      }

      // ---- Process 4 rows ----
      for (int32_t u = 0; u < 4; ++u) {
        const int32_t idx = i + u;

        const char* row;
        if constexpr (useRowNumbers) {
          auto rowNumber = rowNumbers[idx];
          row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
        } else {
          row = rows[idx];
        }

        const auto resultIndex = resultOffset + idx;
        if (row == nullptr) {
          bits::setNull(nulls, resultIndex, true);
          continue;
        }

        const auto rid = rowIdPtr[idx].rowId_;
        if (rawNulls != nullptr && bits::isBitNull(rawNulls, rid)) {
          bits::setNull(nulls, resultIndex, true);
          continue;
        }

        bits::setNull(nulls, resultIndex, false);
        if constexpr (std::is_same_v<T, StringView>) {
          const auto& v = rawValues[rid];
          if (!v.isInline()) {
            stringRefBytes += v.size();
          }
          values[resultIndex] = v;
        } else {
          values[resultIndex] = rawValues[rid];
        }
      }
    }

    // ---- Tail loop ----
    for (; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        bits::setNull(nulls, resultIndex, true);
        continue;
      }

      const auto rid = rowIdPtr[i].rowId_;
      if (rawNulls != nullptr && bits::isBitNull(rawNulls, rid)) {
        bits::setNull(nulls, resultIndex, true);
        continue;
      }

      bits::setNull(nulls, resultIndex, false);
      if constexpr (std::is_same_v<T, StringView>) {
        const auto& v = rawValues[rid];
        if (!v.isInline()) {
          stringRefBytes += v.size();
        }
        values[resultIndex] = v;
      } else {
        values[resultIndex] = rawValues[rid];
      }
    }

    if constexpr (std::is_same_v<T, StringView>) {
      addSharedStringBufferViews(result, flatChild, stringRefBytes);
    }
  }

  template <typename T, bool useRowNumbers>
  void extractPayloadNoNullsSingleContainer(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Single container - direct access without map lookup
    ensureFlatChild(getSingleContainerData(), columnIndex);
    auto* flatChild = getSingleContainerData()
                          ->childAt(columnIndex)
                          ->template as<FlatVector<T>>();
    VELOX_CHECK_NOT_NULL(flatChild);
    const T* rawValues = flatChild->rawValues();
    // Strings: see extractPayloadWithNullsSingleContainer.
    [[maybe_unused]] uint64_t stringRefBytes = 0;

    constexpr vector_size_t kPrefetchDist = 128;

    int32_t i = 0;

    // ---- Main loop: process 4 rows per iteration ----
    for (; i + 3 < numRows; i += 4) {
      // ---- Prefetch next 4 records at distance ----
      const int32_t p = i + kPrefetchDist;
      if (FOLLY_LIKELY(p + 3 < numRows)) {
        __builtin_prefetch(rawValues + rowIdPtr[p].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 1].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 2].rowId_, 0, 1);
        __builtin_prefetch(rawValues + rowIdPtr[p + 3].rowId_, 0, 1);
      }

      // ---- Process 4 rows ----
      for (int32_t u = 0; u < 4; ++u) {
        const int32_t idx = i + u;

        const char* row;
        if constexpr (useRowNumbers) {
          auto rowNumber = rowNumbers[idx];
          row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
        } else {
          row = rows[idx];
        }

        const auto resultIndex = resultOffset + idx;
        if (row == nullptr) {
          result->setNull(resultIndex, true);
          continue;
        }

        result->setNull(resultIndex, false);
        const auto rid = rowIdPtr[idx].rowId_;
        if constexpr (std::is_same_v<T, StringView>) {
          const auto& v = rawValues[rid];
          if (!v.isInline()) {
            stringRefBytes += v.size();
          }
          values[resultIndex] = v;
        } else {
          values[resultIndex] = rawValues[rid];
        }
      }
    }

    // ---- Tail loop ----
    for (; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);
      const auto rid = rowIdPtr[i].rowId_;
      if constexpr (std::is_same_v<T, StringView>) {
        const auto& v = rawValues[rid];
        if (!v.isInline()) {
          stringRefBytes += v.size();
        }
        values[resultIndex] = v;
      } else {
        values[resultIndex] = rawValues[rid];
      }
    }

    if constexpr (std::is_same_v<T, StringView>) {
      addSharedStringBufferViews(result, flatChild, stringRefBytes);
    }
  }

  // ========== Fast scattered extraction (opt-in, 2026-09-27) ==========
  // For the GPU boundary stores: the survivor ids of a probe store arrive in
  // retained-batch order (the row-native join emits matches in probe-row
  // order), so the batch's column is resolved once per batch switch instead of
  // per value, flat columns (the common case: addPayload flattens a filter's
  // dictionaries) are read directly instead of through
  // DecodedVector::valueAt, a null test is only done for batches that may
  // have nulls, and rows ahead are prefetched: the value at 2*kPrefetchDist
  // and, for strings, the body at kPrefetchDist (the body sits in the
  // upstream scan buffer, i.e. usually a cache miss). Results are identical
  // to extractPayloadScattered{NoNulls,WithNulls}; string bodies are still
  // copied into the result.
  template <typename T, bool useRowNumbers>
  void extractPayloadScatteredFast(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    const auto* rowIdPtr = outputRowIds.data();

    // BOOLEAN values are bit-packed: no raw indexing, no prefetch.
    constexpr bool kDirect = !std::is_same_v<T, bool>;
    constexpr int32_t kPrefetchDist = 16;
    auto rawOf = [&](uint32_t b) -> const T* {
      const auto* d = decodedPayloads_[b][columnIndex].get();
      return (kDirect && d->isIdentityMapping() && !d->isConstantMapping())
          ? d->template data<T>()
          : nullptr;
    };

    uint32_t curBatch = std::numeric_limits<uint32_t>::max();
    const DecodedVector* decoded = nullptr;
    const T* raw = nullptr;
    bool batchMayHaveNulls = false;

    for (int32_t i = 0; i < numRows; ++i) {
      if constexpr (kDirect) {
        if (i + 2 * kPrefetchDist < numRows) {
          const auto& f = rowIdPtr[i + 2 * kPrefetchDist];
          const T* p = f.batchId() == curBatch ? raw : rawOf(f.batchId());
          if (p != nullptr) {
            __builtin_prefetch(p + f.rowInBatch(), 0, 1);
          }
        }
        if constexpr (std::is_same_v<T, StringView>) {
          if (i + kPrefetchDist < numRows) {
            const auto& f = rowIdPtr[i + kPrefetchDist];
            const T* p = f.batchId() == curBatch ? raw : rawOf(f.batchId());
            if (p != nullptr) {
              const auto& v = p[f.rowInBatch()];
              if (!v.isInline()) {
                __builtin_prefetch(v.data(), 0, 1);
              }
            }
          }
        }
      }

      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }
      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      const auto& rid = rowIdPtr[i];
      const auto batchIdx = rid.batchId();
      const auto rowInBatch = rid.rowInBatch();
      if (batchIdx != curBatch) {
        curBatch = batchIdx;
        decoded = decodedPayloads_[batchIdx][columnIndex].get();
        raw = rawOf(batchIdx);
        batchMayHaveNulls = decoded->mayHaveNulls();
      }
      if (batchMayHaveNulls && decoded->isNullAt(rowInBatch)) {
        result->setNull(resultIndex, true);
        continue;
      }
      result->setNull(resultIndex, false);
      const T value =
          raw != nullptr ? raw[rowInBatch] : decoded->valueAt<T>(rowInBatch);
      if constexpr (std::is_same_v<T, StringView>) {
        result->set(resultIndex, value);
      } else {
        values[resultIndex] = value;
      }
    }
  }

  // ========== Scattered mode extraction (non-coalesced batches) ==========
  // Optimization: 4-way unrolled prefetch for better cache utilization.
  // Cache data pointers per batch and prefetch future row data locations.

  template <typename T, bool useRowNumbers>
  void extractPayloadScatteredNoNulls(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Simple loop using DecodedVector - no prefetch complexity
    for (int32_t i = 0; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);
      const auto& rid = rowIdPtr[i];
      auto batchIdx = rid.batchId();
      auto rowInBatch = rid.rowInBatch();

      T value = decodedPayloads_[batchIdx][columnIndex]->valueAt<T>(rowInBatch);
      // Strings keep the per-row body copy here: scattered sources are one
      // small buffer per input batch, and per-batch buffer acquisition is
      // O(contributing batches) per extraction call, which loses badly when
      // batches are numerous. Only the coalesced paths share buffers.
      if constexpr (std::is_same_v<T, StringView>) {
        result->set(resultIndex, value);
      } else {
        values[resultIndex] = value;
      }
    }
  }

  template <typename T, bool useRowNumbers>
  void extractPayloadScatteredWithNulls(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Simple loop using DecodedVector - no prefetch complexity
    for (int32_t i = 0; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      const auto& rid = rowIdPtr[i];
      auto batchIdx = rid.batchId();
      auto rowInBatch = rid.rowInBatch();

      // Check for null in the payload
      if (decodedPayloads_[batchIdx][columnIndex]->isNullAt(rowInBatch)) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);
      T value = decodedPayloads_[batchIdx][columnIndex]->valueAt<T>(rowInBatch);
      // Strings keep the per-row body copy here: scattered sources are one
      // small buffer per input batch, and per-batch buffer acquisition is
      // O(contributing batches) per extraction call, which loses badly when
      // batches are numerous. Only the coalesced paths share buffers.
      if constexpr (std::is_same_v<T, StringView>) {
        result->set(resultIndex, value);
      } else {
        values[resultIndex] = value;
      }
    }
  }

  // ========== Multi-container scattered mode extraction ==========
  // Each container has its own decodedPayloads_, indexed by
  // [batchIdx][columnIndex]. Uses containerId_ to find the right container,
  // then batchId()/rowInBatch() to locate data.

  template <typename T, bool useRowNumbers>
  void extractPayloadScatteredNoNullsMulti(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Flat containerId -> decodedPayloads table; rows interleave containers
    // under multi-driver probes, so a per-switch hash lookup runs ~per row.
    std::array<const std::vector<std::vector<std::unique_ptr<DecodedVector>>>*,
               256> payloadsById{};
    for (const auto& [id, container] : allContainers_) {
      payloadsById[id] = &container->decodedPayloads_;
    }
    uint8_t currentContainerId = UINT8_MAX;
    const std::vector<std::vector<std::unique_ptr<DecodedVector>>>*
        currentDecodedPayloads = nullptr;

    for (int32_t i = 0; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);
      const auto& rid = rowIdPtr[i];

      // Switch container if needed
      if (rid.containerId_ != currentContainerId) {
        currentContainerId = rid.containerId_;
        currentDecodedPayloads = payloadsById[currentContainerId];
        VELOX_CHECK(currentDecodedPayloads != nullptr,
                    "Container {} not found", currentContainerId);
      }

      auto batchIdx = rid.batchId();
      auto rowInBatch = rid.rowInBatch();

      VELOX_DCHECK_LT(batchIdx, currentDecodedPayloads->size());
      VELOX_DCHECK_LT(columnIndex, (*currentDecodedPayloads)[batchIdx].size());

      T value =
          (*currentDecodedPayloads)[batchIdx][columnIndex]->valueAt<T>(
              rowInBatch);
      // Strings: per-row body copy (see extractPayloadScatteredNoNulls).
      if constexpr (std::is_same_v<T, StringView>) {
        result->set(resultIndex, value);
      } else {
        values[resultIndex] = value;
      }
    }
  }

  template <typename T, bool useRowNumbers>
  void extractPayloadScatteredWithNullsMulti(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    // Flat containerId -> decodedPayloads table (see NoNullsMulti above).
    std::array<const std::vector<std::vector<std::unique_ptr<DecodedVector>>>*,
               256> payloadsById{};
    for (const auto& [id, container] : allContainers_) {
      payloadsById[id] = &container->decodedPayloads_;
    }
    uint8_t currentContainerId = UINT8_MAX;
    const std::vector<std::vector<std::unique_ptr<DecodedVector>>>*
        currentDecodedPayloads = nullptr;

    for (int32_t i = 0; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      const auto& rid = rowIdPtr[i];

      // Switch container if needed
      if (rid.containerId_ != currentContainerId) {
        currentContainerId = rid.containerId_;
        currentDecodedPayloads = payloadsById[currentContainerId];
        VELOX_CHECK(currentDecodedPayloads != nullptr,
                    "Container {} not found", currentContainerId);
      }

      auto batchIdx = rid.batchId();
      auto rowInBatch = rid.rowInBatch();

      VELOX_DCHECK_LT(batchIdx, currentDecodedPayloads->size());
      VELOX_DCHECK_LT(columnIndex, (*currentDecodedPayloads)[batchIdx].size());

      // Check for null in the payload
      if ((*currentDecodedPayloads)[batchIdx][columnIndex]->isNullAt(
              rowInBatch)) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);
      T value =
          (*currentDecodedPayloads)[batchIdx][columnIndex]->valueAt<T>(
              rowInBatch);
      // Strings: per-row body copy (see extractPayloadScatteredNoNulls).
      if constexpr (std::is_same_v<T, StringView>) {
        result->set(resultIndex, value);
      } else {
        values[resultIndex] = value;
      }
    }
  }

  // ========== End scattered mode extraction implementations ==========
  // ========== End single-container fast path implementations ==========

  template <typename T, bool useRowNumbers>
  void extractPayloadWithNulls(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds,
      bool /*exactSize*/) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());

    BufferPtr& nullBuffer = result->mutableNulls(maxRows);
    auto nulls = nullBuffer->asMutable<uint64_t>();
    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();
    auto* rowIdPtr = outputRowIds.data();

    constexpr vector_size_t kPrefetchDist = 128;

    std::vector<const T*> rawValuesByContainer(maxContainerId_ + 1, nullptr);
    std::vector<const uint64_t*> rawNullsByContainer(
        maxContainerId_ + 1, nullptr);
    // For strings: per-container sources and referenced-byte counters; a
    // BufferView per contributing container is added after the loops.
    [[maybe_unused]] std::vector<const FlatVector<T>*> sourceByContainer(
        maxContainerId_ + 1, nullptr);
    [[maybe_unused]] std::vector<uint64_t> stringRefBytesByContainer(
        maxContainerId_ + 1, 0);
    for (const auto& entry : allContainers_) {
      // Skip containers with no data (e.g., drivers that received no input)
      if (entry.second->owningInputs_.empty()) {
        continue;
      }
      ensureFlatChild(entry.second->owningInputs_[0].get(), columnIndex);
      auto* flatChild = entry.second->owningInputs_[0]
                            ->childAt(columnIndex)
                            ->template as<FlatVector<T>>();
      VELOX_CHECK_NOT_NULL(flatChild);
      rawValuesByContainer[entry.first] = flatChild->rawValues();
      rawNullsByContainer[entry.first] = flatChild->rawNulls();
      sourceByContainer[entry.first] = flatChild;
    }

    int32_t curCid = -1;
    const T* curRaw = nullptr;
    const uint64_t* curNulls = nullptr;

    int32_t pfCid = -1;
    const T* pfRaw = nullptr;

    if (FOLLY_LIKELY(numRows > 0)) {
      curCid = rowIdPtr[0].containerId_;
      curRaw = rawValuesByContainer[curCid];
      curNulls = rawNullsByContainer[curCid];
      VELOX_DCHECK_NOT_NULL(curRaw);
      if (kPrefetchDist < numRows) {
        pfCid = rowIdPtr[kPrefetchDist].containerId_;
        pfRaw = rawValuesByContainer[pfCid];
        VELOX_DCHECK_NOT_NULL(pfRaw);
      }
    }

    int32_t i = 0;

    for (; i + 3 < numRows; i += 4) {
      const int32_t p = i + kPrefetchDist;
      if (FOLLY_LIKELY(p + 3 < numRows)) {
        const auto& r0 = rowIdPtr[p];
        if (FOLLY_UNLIKELY(r0.containerId_ != pfCid)) {
          pfCid = r0.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r0.rowId_, 0, 1);

        const auto& r1 = rowIdPtr[p + 1];
        if (FOLLY_UNLIKELY(r1.containerId_ != pfCid)) {
          pfCid = r1.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r1.rowId_, 0, 1);

        const auto& r2 = rowIdPtr[p + 2];
        if (FOLLY_UNLIKELY(r2.containerId_ != pfCid)) {
          pfCid = r2.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r2.rowId_, 0, 1);

        const auto& r3 = rowIdPtr[p + 3];
        if (FOLLY_UNLIKELY(r3.containerId_ != pfCid)) {
          pfCid = r3.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r3.rowId_, 0, 1);
      }

      for (int32_t u = 0; u < 4; ++u) {
        const int32_t idx = i + u;

        const char* row;
        if constexpr (useRowNumbers) {
          auto rowNumber = rowNumbers[idx];
          row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
        } else {
          row = rows[idx];
        }

        const auto resultIndex = resultOffset + idx;
        if (row == nullptr) {
          bits::setNull(nulls, resultIndex, true);
          continue;
        }

        const auto& rowIdRec = rowIdPtr[idx];
        if (FOLLY_UNLIKELY(rowIdRec.containerId_ != curCid)) {
          curCid = rowIdRec.containerId_;
          curRaw = rawValuesByContainer[curCid];
          curNulls = rawNullsByContainer[curCid];
          VELOX_DCHECK_NOT_NULL(curRaw);
        }

        const auto rid = rowIdRec.rowId_;
        if (curNulls != nullptr && bits::isBitNull(curNulls, rid)) {
          bits::setNull(nulls, resultIndex, true);
          continue;
        }

        bits::setNull(nulls, resultIndex, false);
        if constexpr (std::is_same_v<T, StringView>) {
          const auto& v = curRaw[rid];
          if (!v.isInline()) {
            stringRefBytesByContainer[curCid] += v.size();
          }
          values[resultIndex] = v;
        } else {
          values[resultIndex] = curRaw[rid];
        }
      }
    }

    for (; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        bits::setNull(nulls, resultIndex, true);
        continue;
      }

      const auto& rowIdRec = rowIdPtr[i];
      if (FOLLY_UNLIKELY(rowIdRec.containerId_ != curCid)) {
        curCid = rowIdRec.containerId_;
        curRaw = rawValuesByContainer[curCid];
        curNulls = rawNullsByContainer[curCid];
        VELOX_DCHECK_NOT_NULL(curRaw);
      }

      const auto rid = rowIdRec.rowId_;
      if (curNulls != nullptr && bits::isBitNull(curNulls, rid)) {
        bits::setNull(nulls, resultIndex, true);
        continue;
      }

      bits::setNull(nulls, resultIndex, false);
      if constexpr (std::is_same_v<T, StringView>) {
        const auto& v = curRaw[rid];
        if (!v.isInline()) {
          stringRefBytesByContainer[curCid] += v.size();
        }
        values[resultIndex] = v;
      } else {
        values[resultIndex] = curRaw[rid];
      }
    }

    if constexpr (std::is_same_v<T, StringView>) {
      for (int32_t cid = 0; cid <= maxContainerId_; ++cid) {
        if (stringRefBytesByContainer[cid] > 0) {
          addSharedStringBufferViews(
              result, sourceByContainer[cid], stringRefBytesByContainer[cid]);
        }
      }
    }
  }

  template <typename T, bool useRowNumbers>
  void extractPayloadNoNulls(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      int32_t numRows,
      int32_t columnIndex,
      int32_t resultOffset,
      FlatVector<T>* result,
      std::vector<HybridRowId>& outputRowIds,
      bool /*exactSize*/) {
    auto maxRows = numRows + resultOffset;
    VELOX_DCHECK_LE(maxRows, result->size());
    VELOX_DCHECK_LT(columnIndex, payloadTypes_.size());

    BufferPtr valuesBuffer = result->mutableValues(maxRows);
    auto values = valuesBuffer->asMutableRange<T>();

    auto* rowIdPtr = outputRowIds.data();

    constexpr vector_size_t kPrefetchDist = 128;

    std::vector<const T*> rawValuesByContainer(maxContainerId_ + 1, nullptr);
    // For strings: per-container sources and referenced-byte counters; a
    // BufferView per contributing container is added after the loops.
    [[maybe_unused]] std::vector<const FlatVector<T>*> sourceByContainer(
        maxContainerId_ + 1, nullptr);
    [[maybe_unused]] std::vector<uint64_t> stringRefBytesByContainer(
        maxContainerId_ + 1, 0);
    for (const auto& entry : allContainers_) {
      // Skip containers with no data (e.g., drivers that received no input)
      if (entry.second->owningInputs_.empty()) {
        continue;
      }
      ensureFlatChild(entry.second->owningInputs_[0].get(), columnIndex);
      auto* flatChild = entry.second->owningInputs_[0]
                            ->childAt(columnIndex)
                            ->template as<FlatVector<T>>();
      VELOX_CHECK_NOT_NULL(flatChild);
      rawValuesByContainer[entry.first] = flatChild->rawValues();
      sourceByContainer[entry.first] = flatChild;
    }
    // cached for load
    int32_t curCid = -1;
    const T* curRaw = nullptr;

    // cached for prefetch
    int32_t pfCid = -1;
    const T* pfRaw = nullptr;

    if (FOLLY_LIKELY(numRows > 0)) {
      curCid = rowIdPtr[0].containerId_;
      curRaw = rawValuesByContainer[curCid];
      VELOX_DCHECK_NOT_NULL(curRaw);
      if (kPrefetchDist < numRows) {
        pfCid = rowIdPtr[kPrefetchDist].containerId_;
        pfRaw = rawValuesByContainer[pfCid];
        VELOX_DCHECK_NOT_NULL(pfRaw);
      }
    }

    int32_t i = 0;

    // ---- Main loop: process 4 rows per iteration ----
    for (; i + 3 < numRows; i += 4) {
      // ---- Prefetch next 4 records at distance ----
      const int32_t p = i + kPrefetchDist;
      // Correct bound for prefetching p..p+3:
      if (FOLLY_LIKELY(p + 3 < numRows)) {
        // r0
        const auto& r0 = rowIdPtr[p];
        if (FOLLY_UNLIKELY(r0.containerId_ != pfCid)) {
          pfCid = r0.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r0.rowId_, 0, 1);

        // r1
        const auto& r1 = rowIdPtr[p + 1];
        if (FOLLY_UNLIKELY(r1.containerId_ != pfCid)) {
          pfCid = r1.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r1.rowId_, 0, 1);

        // r2
        const auto& r2 = rowIdPtr[p + 2];
        if (FOLLY_UNLIKELY(r2.containerId_ != pfCid)) {
          pfCid = r2.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r2.rowId_, 0, 1);

        // r3
        const auto& r3 = rowIdPtr[p + 3];
        if (FOLLY_UNLIKELY(r3.containerId_ != pfCid)) {
          pfCid = r3.containerId_;
          pfRaw = rawValuesByContainer[pfCid];
          VELOX_DCHECK_NOT_NULL(pfRaw);
        }
        __builtin_prefetch(pfRaw + r3.rowId_, 0, 1);
      }

      // ---- Consume 4 rows ----
      for (int32_t u = 0; u < 4; ++u) {
        const int32_t idx = i + u;

        const char* row;
        if constexpr (useRowNumbers) {
          auto rowNumber = rowNumbers[idx];
          row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
        } else {
          row = rows[idx];
        }

        const auto resultIndex = resultOffset + idx;
        if (row == nullptr) {
          result->setNull(resultIndex, true);
          continue;
        }

        result->setNull(resultIndex, false);

        const auto& rowIdRec = rowIdPtr[idx];

        // Refresh cached container pointer only when containerId changes.
        if (FOLLY_UNLIKELY(rowIdRec.containerId_ != curCid)) {
          curCid = rowIdRec.containerId_;
          curRaw = rawValuesByContainer[curCid];
          VELOX_DCHECK_NOT_NULL(curRaw);
        }

        const auto rid = rowIdRec.rowId_;
        if constexpr (std::is_same_v<T, StringView>) {
          const auto& v = curRaw[rid];
          if (!v.isInline()) {
            stringRefBytesByContainer[curCid] += v.size();
          }
          values[resultIndex] = v;
        } else {
          values[resultIndex] = curRaw[rid];
        }
      }
    }

    // ---- Tail loop ----
    for (; i < numRows; ++i) {
      const char* row;
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }

      const auto resultIndex = resultOffset + i;
      if (row == nullptr) {
        result->setNull(resultIndex, true);
        continue;
      }

      result->setNull(resultIndex, false);

      const auto& rowIdRec = rowIdPtr[i];
      if (FOLLY_UNLIKELY(rowIdRec.containerId_ != curCid)) {
        curCid = rowIdRec.containerId_;
        curRaw = rawValuesByContainer[curCid];
        VELOX_DCHECK_NOT_NULL(curRaw);
      }

      const auto rid = rowIdRec.rowId_;
      if constexpr (std::is_same_v<T, StringView>) {
        const auto& v = curRaw[rid];
        if (!v.isInline()) {
          stringRefBytesByContainer[curCid] += v.size();
        }
        values[resultIndex] = v;
      } else {
        values[resultIndex] = curRaw[rid];
      }
    }

    if constexpr (std::is_same_v<T, StringView>) {
      for (int32_t cid = 0; cid <= maxContainerId_; ++cid) {
        if (stringRefBytesByContainer[cid] > 0) {
          addSharedStringBufferViews(
              result, sourceByContainer[cid], stringRefBytesByContainer[cid]);
        }
      }
    }
  }

  template <bool useRowNumbers>
  void getRowIdsInternal(
      const char* const* rows,
      folly::Range<const vector_size_t*> rowNumbers,
      uint32_t numRows,
      std::vector<HybridRowId>& outputRowIds) {
    VELOX_CHECK_EQ(numRows, outputRowIds.size());
    // NOTE: For N-way late-m, payloadTypes can be empty (join only stores
    // keys). We still need to extract rowIds for upstream traversal.
    // The rowIdColumnOffset_ is always valid since it's the uint64_t column
    // appended after the key columns.
    constexpr int32_t kPrefetchDist = 16;
    for (int32_t i = 0; i < numRows; ++i) {
      const char* row;
      if (i + kPrefetchDist < numRows) {
        const char* pfRow;
        if constexpr (useRowNumbers) {
          auto pfNumber = rowNumbers[i + kPrefetchDist];
          pfRow = pfNumber >= 0 ? rows[pfNumber] : nullptr;
        } else {
          pfRow = rows[i + kPrefetchDist];
        }
        if (pfRow != nullptr) {
          __builtin_prefetch(pfRow + rowIdColumnOffset_, 0, 1);
        }
      }
      if constexpr (useRowNumbers) {
        auto rowNumber = rowNumbers[i];
        row = rowNumber >= 0 ? rows[rowNumber] : nullptr;
      } else {
        row = rows[i];
      }
      if (row == nullptr) {
        outputRowIds[i] = {0, 0};
      } else {
        auto encodedId =
            *reinterpret_cast<const uint64_t*>(row + rowIdColumnOffset_);
        uint8_t driverId = encodedId >> 56;
        uint64_t rowId = encodedId & ((1ULL << 56) - 1);
        outputRowIds[i] = {driverId, rowId};
      }
    }
  }

  int32_t rowIdColumnOffset_;
  std::vector<RowVectorPtr> owningInputs_;
  const std::vector<TypePtr> keyTypes_;
  const std::vector<TypePtr> payloadTypes_;
  std::vector<TypePtr> types_;
  std::vector<uint64_t> payloadFlatBytesSum_;

  const int numKeys_;
  RowContainer* keys_;

  // null bitmap for each column
  std::vector<char> isNullable_;

  uint64_t totalRows_{0};
  uint32_t totalBatches_{0};

  uint8_t id_{0};
  std::unordered_map<uint8_t, HybridContainer*> allContainers_;
  uint8_t maxContainerId_{0};

  // Controls whether to reorder rows by containerId during extraction.
  // Default true for better cache locality. Can be disabled for testing.
  bool reorderEnabled_{true};

  // Controls whether scattered (non-coalesced) mode is used.
  // In scattered mode, payload batches are kept separate and row IDs
  // encode (batchId, rowInBatch) instead of global row index.
  bool scatteredModeEnabled_{false};
  // 2026-09-27: opt-in fast scattered extraction (extractPayloadScatteredFast).
  bool fastScatteredExtraction_{false};
  // 2026-09-27: worker threads for coalesceBatches (1 = sequential).
  int32_t coalesceThreads_{1};

  // Decoded payload vectors for scattered mode extraction.
  // Outer vector: per batch (same index as owningInputs_)
  // Inner vector: per payload column
  // Using DecodedVector allows efficient access to any encoding (flat,
  // dictionary, lazy).
  std::vector<std::vector<std::unique_ptr<DecodedVector>>> decodedPayloads_;
};

template <>
inline void HybridContainer::extractPayloadTyped<TypeKind::OPAQUE>(
    const char* const* rows,
    folly::Range<const vector_size_t*> rowNumbers,
    int32_t numRows,
    int32_t columnIndex,
    int32_t resultOffset,
    const VectorPtr& result,
    std::vector<HybridRowId>& outputRowIds,
    bool exactSize) {
  VELOX_UNSUPPORTED("HybridContainer doesn't support OPAQUE payload types.");
}

inline void HybridContainer::extractPayload(
    const char* const* rows,
    folly::Range<const vector_size_t*> rowNumbers,
    int32_t numRows,
    int32_t columnIndex,
    int32_t resultOffset,
    const VectorPtr& result,
    std::vector<HybridRowId>& outputRowIds,
    bool exactSize) {
  // Ablation knob (benchmark only, env-gated so no QueryConfig churn):
  // HYBRID_NAIVE_EXTRACT=1 replaces the optimized kernels with the textbook
  // gather described in Velox's "Why Sort is row-based" post -- for each
  // output row, locate the owning input vector, locate the source row, copy
  // that one cell -- with no pre-decoded vectors, no prefetching, no
  // unrolling, and per-cell virtual dispatch. Used to reproduce the
  // published negative result and to attribute our recovery to each
  // mechanism (naive -> +decode/prefetch -> +coalescing).
  static const bool kNaiveExtract =
      (::getenv("HYBRID_NAIVE_EXTRACT") != nullptr);
  if (kNaiveExtract && !owningInputs_.empty()) {
    result->resize(numRows + resultOffset);
    for (int32_t i = 0; i < numRows; ++i) {
      const auto& rid = outputRowIds[i];
      auto* container = this;
      if (!allContainers_.empty()) {
        auto it = allContainers_.find(rid.containerId_);
        if (it != allContainers_.end()) {
          container = it->second;
        }
      }
      const auto& batches = container->owningInputs_;
      int32_t batchIdx;
      int32_t rowInBatch;
      if (container->scatteredModeEnabled_) {
        batchIdx = static_cast<int32_t>(rid.batchId());
        rowInBatch = static_cast<int32_t>(rid.rowInBatch());
      } else {
        batchIdx = 0;
        rowInBatch = static_cast<int32_t>(rid.rowId_);
      }
      if (batchIdx >= static_cast<int32_t>(batches.size())) {
        continue;
      }
      // One cell at a time, through the generic vector copy path.
      result->copy(
          batches[batchIdx]->childAt(columnIndex).get(),
          i + resultOffset,
          rowInBatch,
          1);
    }
    return;
  }
  VELOX_DYNAMIC_TYPE_DISPATCH_ALL(
      extractPayloadTyped,
      result->typeKind(),
      rows,
      rowNumbers,
      numRows,
      columnIndex,
      resultOffset,
      result,
      outputRowIds,
      exactSize);
}

inline void HybridContainer::extractNulls(
    const char* const* rows,
    int32_t numRows,
    int32_t columnIndex,
    const BufferPtr& result,
    std::vector<HybridRowId>& outputRowIds) {
  if (isKey(columnIndex)) {
    keys_->extractNulls(rows, numRows, columnIndex, result);
  } else {
    auto payloadColumnIndex = columnIndex - numKeys_;
    VELOX_DCHECK(result->size() >= bits::nbytes(numRows));
    auto* rawResult = result->asMutable<uint64_t>();
    bits::fillBits(rawResult, 0, numRows, false);
    // NOTE: must index nullability by the payload column index (isNullable_
    // is sized to payloadTypes_) and consider all registered containers.
    if (!anyContainerNullable(payloadColumnIndex)) {
      return;
    }
    std::vector<const uint64_t*> rawNullsByContainer(
        maxContainerId_ + 1, nullptr);
    for (const auto& entry : allContainers_) {
      // Skip containers with no data (e.g., drivers that received no input)
      if (entry.second->owningInputs_.empty()) {
        continue;
      }
      auto* child =
          entry.second->owningInputs_[0]->childAt(payloadColumnIndex).get();
      rawNullsByContainer[entry.first] = child->rawNulls();
    }
    auto* rowIdPtr = outputRowIds.data();
    for (int32_t i = 0; i < numRows; ++i) {
      const char* row = rows[i];
      if (row == nullptr) {
        bits::setBit(rawResult, i, true);
        continue;
      }
      const auto& rec = rowIdPtr[i];
      const auto* nulls = rawNullsByContainer[rec.containerId_];
      if (nulls != nullptr && bits::isBitNull(nulls, rec.rowId_)) {
        bits::setBit(rawResult, i, true);
      }
    }
  }
}

} // namespace facebook::velox::exec
