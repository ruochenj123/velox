/*
 * RowHashJoin.cpp
 *
 * Row-wise hash join operators for comparing row vs column gather in Velox.
 * See RowHashJoin.h for design overview.
 */

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/HostRowVector.h"
#include "velox/experimental/cudf/exec/RowHashJoin.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/DedicatedStream.h"
#include "velox/experimental/cudf/exec/DeferralStats.h"
#include "velox/experimental/cudf/exec/GpuRowOps.cuh"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/exec/RowStoreVector.h"
#include "velox/experimental/cudf/exec/RowOrderBy.h"
#include "velox/experimental/cudf/exec/Utilities.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/CudfConfig.h"

#include "velox/exec/Task.h"
#include "velox/exec/Driver.h"
#include "velox/vector/ComplexVector.h"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_buffer.hpp>

#include <cstdlib>
#include <mutex>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox {

// ============================================================================
// Helpers
// ============================================================================

namespace {

// Align `off` up to `w` (a power of two: 1/2/4/8). EVERY row/accumulator layout
// here must natural-align its fields: the fused kernel copies them with
// `*reinterpret_cast<uint64_t*>` / `<uint32_t*>`, which faults
// (cudaErrorMisalignedAddress) on an unaligned address. Packing tightly is only
// safe when every field is 8 bytes (Q5/Q8) -- the moment a 4-byte column
// precedes an 8-byte one (any mixed-width schema), the 8-byte field lands on a
// 4-byte boundary and the kernel crashes. Natural alignment costs a few padding
// bytes and fixes it.
static inline int32_t alignUp(int32_t off, int32_t w) {
  return (off + w - 1) & ~(w - 1);
}

/// Compute FieldDesc array and row width from a Velox RowType (fixed-width only).
std::pair<std::vector<FieldDesc>, int32_t> computeRowLayout(
    const RowTypePtr& type) {
  std::vector<FieldDesc> fields;
  int32_t offset = 0;
  for (int i = 0; i < type->size(); i++) {
    FieldDesc fd;
    auto kind = type->childAt(i)->kind();
    switch (kind) {
      case TypeKind::BOOLEAN:
      case TypeKind::TINYINT:
        fd.byte_width = 1; break;
      case TypeKind::SMALLINT:
        fd.byte_width = 2; break;
      case TypeKind::INTEGER:
        fd.byte_width = 4; break;
      case TypeKind::BIGINT:
      case TypeKind::DOUBLE:
        fd.byte_width = 8; break;
      case TypeKind::REAL:
        fd.byte_width = 4; break;
      default:
        VELOX_FAIL("RowHashJoin: unsupported TypeKind {}", (int)kind);
    }
    offset = alignUp(offset, fd.byte_width);
    fd.offset = offset;
    fields.push_back(fd);
    offset += fd.byte_width;
  }
  int32_t rowWidth = (offset + 7) & ~7; // 8-byte align
  return {fields, rowWidth};
}

/// Fixed-stride row stores have no null representation. Every table_view
/// that is transposed into a row store MUST be null-free; reading head()
/// under a null mask silently fabricates values (observed on TPC-DS
/// wr_return_amt: identical row counts, diverging content checksums -- see
/// REVIEW-ROUND2.md, 2026-08-17). Hard-fail per the row path's own
/// unsupported-batch rule; the columnar cudf path remains the fallback for
/// nullable data.
void checkTransposeInputNullFree(
    const cudf::table_view& table,
    const char* site) {
  for (int i = 0; i < table.num_columns(); i++) {
    VELOX_CHECK_EQ(
        table.column(i).null_count(),
        0,
        "RowHashJoin {}: column {} has nulls; the fixed-stride row store "
        "cannot represent them (null support tracked in REVIEW-ROUND2.md)",
        site,
        i);
  }
}

/// Transpose a cudf::table_view (already on GPU) into a row buffer on GPU.
/// Returns the row buffer as rmm::device_buffer.
/// Returns the out-of-line string heap (empty when the table has no string
/// columns). String columns' chars are concatenated into one heap and their
/// slots written by stringsToSlots; fixed columns go through columnsToRows.
rmm::device_buffer transposeToRows(
    const cudf::table_view& table,
    const std::vector<FieldDesc>& fields,
    int32_t rowWidth,
    uint8_t* d_row_buffer,
    cudaStream_t stream) {
  int32_t numRows = table.num_rows();
  int32_t numCols = table.num_columns();
  if (numRows == 0 || numCols == 0) return rmm::device_buffer{};
  checkTransposeInputNullFree(table, "transposeToRows");

  // Fixed-width columns: pointer + FieldDesc subset.
  std::vector<const uint8_t*> colPtrs;
  std::vector<FieldDesc> fixedFields;
  std::vector<int> strCols;
  for (int i = 0; i < numCols; i++) {
    if (fields[i].kind == kFieldString) {
      strCols.push_back(i);
      continue;
    }
    colPtrs.push_back(static_cast<const uint8_t*>(table.column(i).head()));
    fixedFields.push_back(fields[i]);
  }
  if (!fixedFields.empty()) {
    columnsToRows(
        colPtrs.data(), fixedFields.data(), fixedFields.size(), numRows,
        rowWidth, d_row_buffer, stream);
  }
  if (strCols.empty()) {
    return rmm::device_buffer{};
  }
  cuda::stream_ref sv(stream);
  // 2026-10-05: every string column's chars size and first offset in ONE
  // device readback (stringColumnSizes). Before: two cudf chars_size() calls
  // per column plus a first-offset read for sliced columns, each a blocking
  // readback that waits for the stream's queued work.
  std::vector<StringSizeRequest> sizeReqs(strCols.size());
  for (size_t k = 0; k < strCols.size(); k++) {
    const auto col = table.column(strCols[k]);
    cudf::strings_column_view scv(col);
    auto offsets = scv.offsets();
    sizeReqs[k].offsets = static_cast<const uint8_t*>(offsets.head());
    sizeReqs[k].off64 = offsets.type().id() == cudf::type_id::INT64 ? 1 : 0;
    sizeReqs[k].pad = 0;
    sizeReqs[k].first = col.offset();
    sizeReqs[k].last = static_cast<int64_t>(col.offset()) + col.size();
  }
  std::vector<int64_t> firstOffs(strCols.size());
  std::vector<int64_t> charBytes(strCols.size());
  stringColumnSizes(
      sizeReqs.data(),
      static_cast<int32_t>(strCols.size()),
      firstOffs.data(),
      charBytes.data(),
      stream);
  int64_t total = 0;
  std::vector<int64_t> bases(strCols.size());
  for (size_t k = 0; k < strCols.size(); k++) {
    bases[k] = total;
    total += charBytes[k];
  }
  rmm::device_buffer heap(total, sv);
  for (size_t k = 0; k < strCols.size(); k++) {
    const auto col = table.column(strCols[k]);
    cudf::strings_column_view scv(col);
    auto offsets = scv.offsets();
    const bool off64 = offsets.type().id() == cudf::type_id::INT64;
    // offsets() is the UNSLICED child; offsets are absolute into the chars
    // buffer, so for a sliced column skip col.offset() entries and subtract
    // the first offset when relocating bytes into the combined heap.
    const uint8_t* offBase = static_cast<const uint8_t*>(offsets.head()) +
        static_cast<int64_t>(col.offset()) * (off64 ? 8 : 4);
    const int64_t firstOff = firstOffs[k];
    const int64_t bytes = charBytes[k];
    const uint8_t* chars =
        reinterpret_cast<const uint8_t*>(scv.chars_begin(sv));
    if (bytes > 0) {
      cudaMemcpyAsync(
          static_cast<uint8_t*>(heap.data()) + bases[k],
          chars + firstOff, bytes, cudaMemcpyDeviceToDevice, stream);
    }
    stringsToSlots(
        offBase,
        off64,
        chars,
        bases[k] - firstOff,
        numRows,
        d_row_buffer,
        rowWidth,
        fields[strCols[k]].offset,
        stream);
  }
  return heap;
}

/// Map cudf type to byte width.
int32_t cudfTypeWidth(cudf::type_id id) {
  switch (id) {
    case cudf::type_id::INT8:
    case cudf::type_id::BOOL8:
      return 1;
    case cudf::type_id::INT16:
      return 2;
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
      return 4;
    case cudf::type_id::INT64:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return 8;
    case cudf::type_id::FLOAT32:
      return 4;
    default:
      VELOX_FAIL("RowHashJoin: unsupported cudf type_id {}", (int)id);
  }
}

/// Extract all join-key columns from a fixed-stride row store into separate
/// device buffers and append a matching cudf::column_view for each. Supports
/// composite (multi-column) keys: cudf::hash_join compares row-wise across all
/// key columns. Buffers are appended to `outBuffers` (ownership) and views to
/// `outViews`; the caller must keep `outBuffers` alive as long as the views /
/// any hash_join built from them are used (the build key table is referenced
/// by cudf::hash_join for its lifetime).
void extractKeyColumns(
    const GpuFixedRowStore& store,
    const std::vector<FieldDesc>& fields,
    const std::vector<cudf::size_type>& keyColIndices,
    int64_t numRows,
    cuda::stream_ref stream,
    std::vector<rmm::device_buffer>& outBuffers,
    std::vector<cudf::column_view>& outViews) {
  for (auto colIdx : keyColIndices) {
    VELOX_CHECK(
        fields[colIdx].kind == kFieldFixed,
        "RowHashJoin: string join keys are not supported by the row path");
    int32_t keyOffset = fields[colIdx].offset;
    int32_t keyWidth = fields[colIdx].byte_width;
    rmm::device_buffer buf(numRows * keyWidth, stream);
    extractKeysFromRows(
        store, keyOffset, keyWidth, buf.data(), stream.get());
    // View captures buf.data() before the move; rmm move preserves the device
    // pointer, so the view stays valid once buf is moved into outBuffers.
    outViews.emplace_back(
        cudf::data_type{
            keyWidth == 8 ? cudf::type_id::INT64 : cudf::type_id::INT32},
        static_cast<cudf::size_type>(numRows),
        buf.data(), nullptr, 0);
    outBuffers.push_back(std::move(buf));
  }
}

/// Compute FieldDesc from a cudf::table_view's column types.
std::pair<std::vector<FieldDesc>, int32_t> computeRowLayoutFromTable(
    const cudf::table_view& table) {
  std::vector<FieldDesc> fields;
  int32_t offset = 0;
  for (int i = 0; i < table.num_columns(); i++) {
    FieldDesc fd;
    if (table.column(i).type().id() == cudf::type_id::STRING) {
      // Out-of-line strings (2026-08-21): 16B slot, 8-aligned.
      fd.byte_width = kRowStrSlotBytes;
      fd.kind = kFieldString;
      offset = alignUp(offset, 8);
    } else {
      fd.byte_width = cudfTypeWidth(table.column(i).type().id());
      offset = alignUp(offset, fd.byte_width);
    }
    fd.offset = offset;
    fields.push_back(fd);
    offset += fd.byte_width;
  }
  int32_t rowWidth = (offset + 7) & ~7;
  return {fields, rowWidth};
}

/// Compute FieldDesc from a cudf::table_view, EXCLUDING one column.
/// The excluded column (e.g. join key) is kept columnar to avoid
/// a redundant transpose + extract cycle.
std::pair<std::vector<FieldDesc>, int32_t> computeRowLayoutFromTableExcluding(
    const cudf::table_view& table, int32_t skipColIdx) {
  std::vector<FieldDesc> fields;
  int32_t offset = 0;
  for (int i = 0; i < table.num_columns(); i++) {
    if (i == skipColIdx) continue;
    FieldDesc fd;
    fd.byte_width = cudfTypeWidth(table.column(i).type().id());
    offset = alignUp(offset, fd.byte_width);
    fd.offset = offset;
    fields.push_back(fd);
    offset += fd.byte_width;
  }
  int32_t rowWidth = (offset + 7) & ~7;
  return {fields, rowWidth};
}

/// Transpose a cudf::table_view into a row buffer, EXCLUDING one column.
void transposeToRowsExcluding(
    const cudf::table_view& table,
    const std::vector<FieldDesc>& fields,
    int32_t rowWidth,
    int32_t skipColIdx,
    uint8_t* d_row_buffer,
    cudaStream_t stream) {
  int32_t numRows = table.num_rows();
  int32_t numCols = table.num_columns() - 1;
  if (numRows == 0 || numCols <= 0) return;
  checkTransposeInputNullFree(table, "transposeToRowsSkip");

  std::vector<const uint8_t*> colPtrs;
  colPtrs.reserve(numCols);
  for (int i = 0; i < table.num_columns(); i++) {
    if (i == skipColIdx) continue;
    colPtrs.push_back(static_cast<const uint8_t*>(table.column(i).head()));
  }

  columnsToRows(
      colPtrs.data(), fields.data(), numCols, numRows, rowWidth,
      d_row_buffer, stream);
}

/// Compute a KEY-ONLY row layout: FieldDesc for just the key columns (in
/// keyColIndices order), packed contiguously. Gives the fingerprint verify a
/// row-native build key while the payload is fetched columnar.
std::pair<std::vector<FieldDesc>, int32_t> computeKeyRowLayout(
    const cudf::table_view& table,
    const std::vector<cudf::size_type>& keyColIndices) {
  std::vector<FieldDesc> fields;
  int32_t offset = 0;
  for (auto idx : keyColIndices) {
    FieldDesc fd;
    fd.byte_width = cudfTypeWidth(table.column(idx).type().id());
    offset = alignUp(offset, fd.byte_width);
    fd.offset = offset;
    fields.push_back(fd);
    offset += fd.byte_width;
  }
  int32_t rowWidth = (offset + 7) & ~7;
  return {fields, rowWidth};
}

/// Transpose ONLY the key columns (keyColIndices order) into a contiguous
/// key-row buffer laid out per `fields`.
void transposeKeyColumnsToRows(
    const cudf::table_view& table,
    const std::vector<cudf::size_type>& keyColIndices,
    const std::vector<FieldDesc>& fields,
    int32_t rowWidth,
    uint8_t* d_row_buffer,
    cudaStream_t stream) {
  int32_t numRows = table.num_rows();
  int32_t numCols = static_cast<int32_t>(keyColIndices.size());
  if (numRows == 0 || numCols == 0) return;
  checkTransposeInputNullFree(table, "transposeKeyColumnsToRows");
  std::vector<const uint8_t*> colPtrs;
  colPtrs.reserve(numCols);
  for (auto idx : keyColIndices) {
    colPtrs.push_back(static_cast<const uint8_t*>(table.column(idx).head()));
  }
  columnsToRows(
      colPtrs.data(), fields.data(), numCols, numRows, rowWidth, d_row_buffer,
      stream);
}

} // namespace

// ============================================================================
// RowHashJoinBridge
// ============================================================================

void RowHashJoinBridge::setBuildData(std::shared_ptr<BuildData> data) {
  std::vector<ContinuePromise> promises;
  {
    std::lock_guard<std::mutex> l(mutex_);
    VELOX_CHECK(buildData_ == nullptr, "Build data already set");
    buildData_ = std::move(data);
    promises = std::move(promises_);
  }
  notify(std::move(promises));
}

std::shared_ptr<RowHashJoinBridge::BuildData>
RowHashJoinBridge::dataOrFuture(ContinueFuture* future) {
  std::lock_guard<std::mutex> l(mutex_);
  if (buildData_) {
    return buildData_;  // All probes share the same data
  }
  promises_.emplace_back("RowHashJoinBridge::dataOrFuture");
  *future = promises_.back().getSemiFuture();
  return nullptr;
}

void RowHashJoinBridge::setBuildStream(cuda::stream_ref stream) {
  std::lock_guard<std::mutex> l(mutex_);
  buildStream_ = stream;
}

std::optional<cuda::stream_ref> RowHashJoinBridge::getBuildStream() {
  std::lock_guard<std::mutex> l(mutex_);
  return buildStream_;
}

// ============================================================================
// RowHashJoinBuild
// ============================================================================

RowHashJoinBuild::RowHashJoinBuild(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::HashJoinNode> joinNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          nullptr,
          joinNode->id(),
          "RowHashJoinBuild",
          nvtx3::rgb{139, 69, 19}, // Saddle Brown
          NvtxMethodFlag::kAll,
          std::nullopt,
          joinNode),
      joinNode_(joinNode) {}

void RowHashJoinBuild::doAddInput(RowVectorPtr input) {
  if (input->size() > 0) {
    inputs_.push_back(std::move(input));
  }
}

bool RowHashJoinBuild::needsInput() const {
  return !noMoreInput_;
}

RowVectorPtr RowHashJoinBuild::doGetOutput() {
  return nullptr;
}

void RowHashJoinBuild::doNoMoreInput() {
  Operator::noMoreInput();
  {
    const auto& jcfg = CudfConfig::getInstance();
    if (jcfg.benchmarkBoundaryBuildDefer && driverProvStore_ == nullptr) {
      // 2026-09-30: the retained batches are only COLLECTED here (kept as
      // they came, a filter's views included) and merged by the background
      // task in one copy (coalesceFrom, as the sort store) -- was addBatch per
      // batch (a flatten through addPayload) + HybridContainer::coalesceBatches.
      std::vector<RowVectorPtr> retained;
      for (auto& inp : inputs_) {
        auto rsv = std::dynamic_pointer_cast<RowStoreVector>(inp);
        if (rsv == nullptr || !rsv->hasProvenance()) {
          continue;
        }
        if (driverProvStore_ == nullptr) {
          driverProvStore_ = std::make_shared<BoundaryHostStore>(
              rsv->provenanceStore()->rowType(), pool(), /*scattered=*/false);
        }
        for (const auto& hb : rsv->provenanceStore()->batches()) {
          retained.push_back(hb);
          driverProvRows_ += hb->size();
        }
      }
      if (driverProvStore_ != nullptr) {
        auto store = driverProvStore_;
        const auto& bcfg = CudfConfig::getInstance();
        const int32_t buildThreads = bcfg.benchmarkBuildCoalesceThreads >= 0
            ? bcfg.benchmarkBuildCoalesceThreads
            : bcfg.benchmarkCoalesceThreads;
        coalesceDone_ = std::async(std::launch::async, [store, buildThreads, retained = std::move(retained)]() mutable -> int64_t {
                          const auto t0 = std::chrono::steady_clock::now();
                          store->coalesceFrom(retained, buildThreads);
                          // Drop the sources now: the closure lives as long
                          // as the future does.
                          retained = {};
                          return std::chrono::duration_cast<
                                     std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - t0)
                              .count();
                        }).share();
      }
    }
  }
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<exec::Driver>> peers;
  if (!operatorCtx_->task()->allPeersFinished(
          planNodeId(), operatorCtx_->driver(), &future_, promises, peers)) {
    return;
  }

  // Collect all peers' inputs (own first, then peers in this order: the
  // GPU concat order AND the per-driver chunk order below).
  const size_t ownInputCount = inputs_.size();
  std::vector<size_t> peerInputCounts;
  for (auto& peer : peers) {
    auto op = peer->findOperator(planNodeId());
    auto* build = dynamic_cast<RowHashJoinBuild*>(op);
    VELOX_CHECK_NOT_NULL(build);
    peerInputCounts.push_back(build->inputs_.size());
    inputs_.insert(inputs_.end(), build->inputs_.begin(), build->inputs_.end());
  }

  SCOPE_EXIT {
    peers.clear();
    for (auto& promise : promises) {
      promise.setValue();
    }
  };

  // Dedicated build stream (see DedicatedStream.h): the build's
  // synchronize() must not wait behind other drivers' pooled work.
  auto stream = acquireDedicatedStream();

  // EMPTY build (no batch reached any build driver): publish an empty
  // BuildData so the probe short-circuits to zero matches instead of
  // indexing inputs_[0] on an empty vector.
  if (inputs_.empty()) {
    RowHashJoinBridge::BuildData bd;
    bd.numRows = 0;
    bd.rowWidth = 0;
    bd.boundaryHybrid = CudfConfig::getInstance().benchmarkBoundaryHybrid;
    auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
        operatorCtx_->driverCtx()->splitGroupId, planNodeId());
    auto rowBridge = std::dynamic_pointer_cast<RowHashJoinBridge>(joinBridge);
    VELOX_CHECK_NOT_NULL(rowBridge);
    rowBridge->setBuildStream(stream);
    rowBridge->setBuildData(
        std::make_shared<RowHashJoinBridge::BuildData>(std::move(bd)));
    return;
  }

  // Check if inputs are RowStoreVectors (already in row layout on GPU)
  auto firstRowStore = std::dynamic_pointer_cast<RowStoreVector>(inputs_[0]);

  int64_t numRows = 0;
  int32_t rowWidth = 0;
  std::vector<FieldDesc> fields;
  rmm::device_buffer rowBuffer;
  rmm::device_buffer fieldsBuffer;
  // Null sidecar for the combined build store (2026-08-17 null support).
  rmm::device_buffer buildNullBuffer;
  rmm::device_buffer buildCharsBuffer; // out-of-line string heap
  std::vector<std::string> buildFieldNames; // pruned-pack names (by-name keys)
  int32_t buildNullStride = 0;
  std::vector<rmm::device_buffer> keyBuffers;
  std::shared_ptr<cudf::hash_join> hashJoin;

  // ---- Row-native N:M matcher (CudfConfig::benchmarkRowTable) ----
  // Build the chained multimap DIRECTLY over the key rows of the row store
  // (keys-only store under boundary-hybrid; full row store otherwise). In
  // this mode neither extractKeyColumns nor cudf::hash_join runs at all:
  // keyBuffers stay empty and hashJoin stays null.
  const bool useRowTable = CudfConfig::getInstance().benchmarkRowTable;
  RowNativeHashTable rowTable{};
  rmm::device_buffer rowTableHeads;
  rmm::device_buffer rowTableNextFp;
  rmm::device_buffer rowTablePackedKeys;
  bool hasRowTable = false;
  auto buildRowTable = [&](const GpuFixedRowStore& store,
                           const std::vector<FieldDesc>& storeFields,
                           const std::vector<cudf::size_type>& keyIdx) {
    VELOX_CHECK_LE(
        keyIdx.size(),
        static_cast<size_t>(kRowTableMaxKeys),
        "row-table matcher: too many join key columns");
    RowKeyLayout kl{};
    kl.numKeys = static_cast<int32_t>(keyIdx.size());
    for (int32_t k = 0; k < kl.numKeys; k++) {
      kl.offset[k] = storeFields[keyIdx[k]].offset;
      kl.width[k] = storeFields[keyIdx[k]].byte_width;
      VELOX_CHECK(
          kl.width[k] == 4 || kl.width[k] == 8,
          "row-table matcher: fixed-width 4/8-byte keys only");
    }
    const int32_t cap = rowTableCapacity(store.num_rows);
    rowTableHeads = rmm::device_buffer(
        static_cast<size_t>(cap) * sizeof(int32_t), stream);
    rowTableNextFp = rmm::device_buffer(
        static_cast<size_t>(std::max<int32_t>(store.num_rows, 1)) *
            sizeof(uint64_t),
        stream);
    rowTable.heads = static_cast<int32_t*>(rowTableHeads.data());
    rowTable.nextFp = static_cast<uint64_t*>(rowTableNextFp.data());
    rowTable.capacity = cap;
    rowTable.numRows = store.num_rows;
    rowTable.buildStore = store;
    rowTable.keys = kl;

    // ---- Composite-key range packing (benchmarkRowTablePackKeys) ----
    // One min/max pass over the build keys, one 2K-word D2H at build finalize
    // (the only sync this adds, once per join). Pack engages iff the summed
    // per-key bit-widths fit one uint64; otherwise the table runs unpacked.
    RowKeyPack pack{};
    if (CudfConfig::getInstance().benchmarkRowTablePackKeys &&
        kl.numKeys >= 2 && store.num_rows > 0) {
      const size_t mmWords = 2 * static_cast<size_t>(kl.numKeys);
      rmm::device_buffer dMinmax(mmWords * sizeof(uint64_t), stream);
      auto* mm = static_cast<uint64_t*>(dMinmax.data());
      // mins pre-filled with 0xFF (UINT64_MAX), maxs with 0x00.
      cudaMemsetAsync(
          mm, 0xFF, static_cast<size_t>(kl.numKeys) * sizeof(uint64_t),
          stream.get());
      cudaMemsetAsync(
          mm + kl.numKeys, 0x00,
          static_cast<size_t>(kl.numKeys) * sizeof(uint64_t), stream.get());
      rowTableComputeKeyMinMax(store, kl, mm, stream.get());
      std::vector<uint64_t> hostMinmax(mmWords);
      cudaMemcpyAsync(
          hostMinmax.data(), mm, mmWords * sizeof(uint64_t),
          cudaMemcpyDeviceToHost, stream.get());
      stream.sync();
      int32_t totalBits = 0;
      for (int32_t k = 0; k < kl.numKeys; k++) {
        const uint64_t mn = hostMinmax[k];
        const uint64_t mx = hostMinmax[kl.numKeys + k];
        const uint64_t span = mx - mn;
        pack.mins[k] = mn;
        pack.spans[k] = span;
        // Cap at 63: a zero-span key contributes 0 bits and rel is always 0,
        // but a shift amount of 64 would be UB.
        pack.shifts[k] = std::min<int32_t>(totalBits, 63);
        totalBits += span == 0 ? 0 : 64 - __builtin_clzll(span);
      }
      if (totalBits <= 64) {
        pack.enabled = 1;
        // <= 32 bits: the fingerprint IS the packed key -> verify-free walk,
        // no stored-key array needed. Otherwise store packedKeys[numRows] so
        // verify is one dense 8-byte load instead of K strided row loads.
        pack.exactFp = totalBits <= 32 ? 1 : 0;
        if (!pack.exactFp) {
          rowTablePackedKeys = rmm::device_buffer(
              static_cast<size_t>(store.num_rows) * sizeof(uint64_t), stream);
          rowTable.packedKeys =
              static_cast<const uint64_t*>(rowTablePackedKeys.data());
        }
        addRuntimeStat(
            "rowTablePackedKeyBits", RuntimeCounter(totalBits));
      }
    }
    rowTable.pack = pack;

    buildRowNativeHashTable(rowTable, stream.get());
    hasRowTable = true;
  };
  // Matcher-build phase timing (row table build vs extract+cudf::hash_join),
  // reported as "matcherBuildWallNanos" when benchmarkLogGatherTime is set.
  cudaEvent_t mbStart, mbEnd;
  const bool timeMatcherBuild =
      CudfConfig::getInstance().benchmarkLogGatherTime;
  bool matcherBuildTimed = false;
  // [Benchmark] --phase_timers: host wall time of the same phase, closed by a
  // stream sync ("hashBuildHostNanos"; same name in CudfHashJoinBuild).
  const bool phaseTimersBuild = CudfConfig::getInstance().benchmarkPhaseTimers;
  std::chrono::steady_clock::time_point tpHashBuild;
  auto matcherBuildBegin = [&]() {
    if (phaseTimersBuild) {
      // Open the phase on a drained stream: row uploads / transposes queued
      // before must not be charged to the hash-table construction.
      stream.sync();
      tpHashBuild = std::chrono::steady_clock::now();
    }
    if (timeMatcherBuild) {
      cudaEventCreate(&mbStart);
      cudaEventCreate(&mbEnd);
      cudaEventRecord(mbStart, stream.get());
      matcherBuildTimed = true;
    }
  };
  auto matcherBuildEnd = [&]() {
    if (matcherBuildTimed) {
      cudaEventRecord(mbEnd, stream.get());
      cudaEventSynchronize(mbEnd);
      float ms = 0;
      cudaEventElapsedTime(&ms, mbStart, mbEnd);
      addRuntimeStat(
          "matcherBuildWallNanos",
          RuntimeCounter(
              static_cast<int64_t>(ms * 1e6), RuntimeCounter::Unit::kNanos));
      cudaEventDestroy(mbStart);
      cudaEventDestroy(mbEnd);
      matcherBuildTimed = false;
    }
    if (phaseTimersBuild) {
      stream.sync();
      addRuntimeStat(
          "hashBuildHostNanos",
          RuntimeCounter(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - tpHashBuild)
                  .count(),
              RuntimeCounter::Unit::kNanos));
    }
  };

  // ---- Boundary-hybrid build (CudfConfig::benchmarkBoundaryHybrid) ----
  // The upstream CudfFromVelox packed ONLY the join-key columns to the GPU
  // (keys-only row layout, join-key order) and attached the full host
  // batches to each RowStoreVector. Here the keys concatenate exactly like
  // the normal RowStoreVector path (so cudf::hash_join's build row ids are
  // global over the concatenation), while the payload batches are fed — in
  // the SAME order — into a host-side BoundaryHostStore whose prefix sums
  // invert global row id -> (batchId, rowInBatch). Build payload bytes never
  // touch PCIe.
  const bool boundaryBuild =
      firstRowStore != nullptr && firstRowStore->boundaryKeysOnly();
  std::shared_ptr<BoundaryHostStore> boundaryStore;
  bool buildDeferredV2 = false;
  bool perDriverCoalesced = false;
  std::shared_ptr<LazyMultiBoundaryHostStore> multiStore;
  std::vector<int64_t> chunkRows;
  int32_t rowIdFieldOffset = -1;
  int32_t rowIdFieldIndex = -1;
  if (driverProvStore_ != nullptr) {
    // Own chunk first, then peers in collection order: the same order the
    // inputs were concatenated above, so global build row ids line up.
    // 2026-09-27: the coalesces are NOT joined here any more; their futures go
    // into the lazy store and the probe's first gather waits for them.
    std::vector<std::shared_ptr<BoundaryHostStore>> chunks;
    std::vector<std::shared_future<int64_t>> pending;
    std::vector<int64_t> hostRows; // retained rows per chunk
    chunks.push_back(driverProvStore_);
    pending.push_back(coalesceDone_);
    hostRows.push_back(driverProvRows_);
    // Row count of each chunk, in chunk order, from the input segments.
    auto segRows = [&](size_t begin, size_t count) {
      int64_t r = 0;
      for (size_t i = begin; i < begin + count; i++) {
        r += inputs_[i]->size();
      }
      return r;
    };
    chunkRows.push_back(segRows(0, ownInputCount));
    size_t segBegin = ownInputCount;
    size_t pi = 0;
    for (auto& peer : peers) {
      auto* pb = dynamic_cast<RowHashJoinBuild*>(peer->findOperator(planNodeId()));
      VELOX_CHECK_NOT_NULL(pb);
      const size_t cnt = peerInputCounts[pi++];
      if (pb->driverProvStore_ != nullptr) {
        chunks.push_back(pb->driverProvStore_);
        pending.push_back(pb->coalesceDone_);
        hostRows.push_back(pb->driverProvRows_);
        chunkRows.push_back(segRows(segBegin, cnt));
      } else {
        VELOX_CHECK_EQ(segRows(segBegin, cnt), 0);
      }
      segBegin += cnt;
    }
    multiStore = std::make_shared<LazyMultiBoundaryHostStore>(
        std::move(chunks), std::move(pending), hostRows);
    addRuntimeStat("boundaryBuildPerDriverCoalesce", RuntimeCounter(1));
    perDriverCoalesced = true;
    buildDeferredV2 = true;
  }

  if (firstRowStore) {
    // ---- RowStoreVector path: concatenate GPU row buffers ----
    rowWidth = firstRowStore->rowWidth();
    fields = firstRowStore->hostFields();

    // Out-of-line strings: the combined store gets ONE heap; each chunk's
    // heap is appended and its slots rebased by the chunk's heap base.
    int64_t totalCharsBuild = 0;
    for (auto& inp : inputs_) {
      if (auto r = std::dynamic_pointer_cast<RowStoreVector>(inp)) {
        totalCharsBuild += r->charsBytes();
      }
    }
    rmm::device_buffer strFieldOffsetsDev;
    int32_t numStrFields = 0;
    if (totalCharsBuild > 0) {
      buildCharsBuffer = rmm::device_buffer(totalCharsBuild, stream);
      auto strOffs = firstRowStore->stringFieldOffsets();
      numStrFields = static_cast<int32_t>(strOffs.size());
      strFieldOffsetsDev = rmm::device_buffer(
          strOffs.data(), strOffs.size() * sizeof(int32_t), stream);
    }
    int64_t charsOffset = 0;

    // CROSS-STREAM ORDERING (2026-08-21 fix): each input row store was
    // filled by an H2D copy on ITS PRODUCER'S stream (CudfFromVelox's
    // per-operator row stream, async mode on the build side). The D2D
    // concatenation below runs on THIS build's stream, so without an
    // explicit dependency it can read buffers whose H2D is still in
    // flight: right row counts, partially stale contents -> lost matches,
    // nondeterministic, scaling with batch size and driver count (found at
    // SF30 / 24 drivers / 100K batches; invisible at SF1). Make the build
    // stream wait on every distinct producer stream via events.
    {
      std::vector<cudaStream_t> waited;
      for (auto& inp : inputs_) {
        auto r = std::dynamic_pointer_cast<RowStoreVector>(inp);
        if (r == nullptr) {
          continue;
        }
        cudaStream_t ps = r->stream().get();
        if (ps == stream.get() ||
            std::find(waited.begin(), waited.end(), ps) != waited.end()) {
          continue;
        }
        waited.push_back(ps);
        cudaEvent_t ev;
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        cudaEventRecord(ev, ps);
        cudaStreamWaitEvent(stream.get(), ev, 0);
        cudaEventDestroy(ev);
      }
    }

    // Compute total rows
    for (auto& inp : inputs_) {
      numRows += inp->size();
    }

    // Null sidecar (2026-08-17): if ANY input carries one, the combined
    // store needs one; inputs without contribute zeroed (all-valid) bytes.
    for (auto& inp : inputs_) {
      if (auto r = std::dynamic_pointer_cast<RowStoreVector>(inp)) {
        if (r->nullStride() > 0) {
          VELOX_CHECK(
              buildNullStride == 0 || buildNullStride == r->nullStride(),
              "row store null strides disagree across build batches");
          buildNullStride = r->nullStride();
        }
      }
    }
    if (buildNullStride > 0) {
      buildNullBuffer =
          rmm::device_buffer(numRows * buildNullStride, stream);
    }

    // Allocate combined buffer and copy each chunk
    int64_t totalBytes = numRows * rowWidth;
    rowBuffer = rmm::device_buffer(totalBytes, stream);
    int64_t offset = 0;
    int64_t nullOffset = 0;
    // Per-batch (row start, heap base) for ONE batched rebase launch after
    // the copies (2026-09-08; was one rebase launch per appended batch).
    std::vector<int64_t> batchRowStart;
    std::vector<int64_t> batchHeapBase;
    for (auto& inp : inputs_) {
      auto rsv = std::dynamic_pointer_cast<RowStoreVector>(inp);
      VELOX_CHECK_NOT_NULL(rsv);
      VELOX_CHECK_EQ(
          rsv->rowWidth(),
          rowWidth,
          "row join build: input row layouts disagree (row width)");
      int64_t chunkBytes = rsv->gpuRowBytes();
      if (chunkBytes > 0) {
        cudaMemcpyAsync(
            static_cast<uint8_t*>(rowBuffer.data()) + offset,
            rsv->gpuRowData(), chunkBytes,
            cudaMemcpyDeviceToDevice, stream.get());
        if (numStrFields > 0) {
          batchRowStart.push_back(offset / rowWidth);
          batchHeapBase.push_back(charsOffset);
        }
        if (rsv->charsBytes() > 0) {
          cudaMemcpyAsync(
              static_cast<uint8_t*>(buildCharsBuffer.data()) + charsOffset,
              rsv->charsData(), rsv->charsBytes(),
              cudaMemcpyDeviceToDevice, stream.get());
          charsOffset += rsv->charsBytes();
        }
        offset += chunkBytes;
      }
      if (buildNullStride > 0 && rsv->size() > 0) {
        const int64_t nb =
            static_cast<int64_t>(rsv->size()) * buildNullStride;
        if (rsv->nullStride() > 0) {
          cudaMemcpyAsync(
              static_cast<uint8_t*>(buildNullBuffer.data()) + nullOffset,
              rsv->gpuRowData() + rsv->gpuRowBytes(),
              nb, cudaMemcpyDeviceToDevice, stream.get());
        } else {
          cudaMemsetAsync(
              static_cast<uint8_t*>(buildNullBuffer.data()) + nullOffset,
              0, nb, stream.get());
        }
        nullOffset += nb;
      }
      if (boundaryBuild) {
        // Host retention IN GPU-CONCAT ORDER: this loop appends host batches
        // in exactly the order their key rows were appended above, which is
        // what makes hostStore->idForGlobalRow() the inverse of the GPU's
        // global build row id.
        VELOX_CHECK(
            rsv->boundaryKeysOnly(),
            "boundary-hybrid build: mixed keys-only and full-row inputs");
        const auto& hostBatches = rsv->boundaryHostBatches();
        VELOX_CHECK(
            rsv->size() == 0 || !hostBatches.empty(),
            "boundary-hybrid build: input lost its host payload");
        if (boundaryStore == nullptr && !hostBatches.empty()) {
          auto hostType =
              std::dynamic_pointer_cast<const RowType>(hostBatches[0]->type());
          VELOX_CHECK_NOT_NULL(hostType);
          boundaryStore = std::make_shared<BoundaryHostStore>(
              hostType,
              pool(),
              /*scattered=*/false);
        }
        for (const auto& hb : hostBatches) {
          boundaryStore->addBatch(hb);
        }
        rsv->clearBoundaryPayload(); // store holds the refs now
      } else if (rsv->hasProvenance() && !perDriverCoalesced) {
        // v2 build-side deferral: this input's retained host batches join
        // ONE build store in GPU-concat order, so the global row ids the
        // matcher produces index it directly.
        if (boundaryStore == nullptr) {
          boundaryStore = std::make_shared<BoundaryHostStore>(
              rsv->provenanceStore()->rowType(),
              pool(),
              /*scattered=*/false);
          buildDeferredV2 = true;
        }
        for (const auto& hb : rsv->provenanceStore()->batches()) {
          boundaryStore->addBatch(hb);
        }
      }
    }
    if (numStrFields > 0 && !batchRowStart.empty()) {
      batchRowStart.push_back(offset / rowWidth);
      rmm::device_buffer rowStartDev(
          batchRowStart.data(),
          batchRowStart.size() * sizeof(int64_t),
          stream);
      rmm::device_buffer heapBaseDev(
          batchHeapBase.data(),
          batchHeapBase.size() * sizeof(int64_t),
          stream);
      rebaseStringOffsetsBatched(
          static_cast<uint8_t*>(rowBuffer.data()),
          offset / rowWidth,
          rowWidth,
          static_cast<const int32_t*>(strFieldOffsetsDev.data()),
          numStrFields,
          static_cast<const int64_t*>(rowStartDev.data()),
          static_cast<const int64_t*>(heapBaseDev.data()),
          static_cast<int32_t>(batchHeapBase.size()),
          stream.get());
      stream.sync(); // rowStartDev/heapBaseDev die at scope exit
    }
    if (multiStore != nullptr) {
      VELOX_CHECK_EQ(
          multiStore->totalRows(),
          numRows,
          "boundary-hybrid build: per-driver retention rows != GPU key rows");
    }
    if ((boundaryBuild || buildDeferredV2) && boundaryStore != nullptr) {
      VELOX_CHECK_EQ(
          boundaryStore->totalRows(),
          numRows,
          "boundary-hybrid build: host retention rows != GPU key rows");
      // Layer 3 (2026-09-03): coalesce the retained build payload into one
      // contiguous batch (global row ids == GPU build row ids), so the probe
      // gathers survivors with the CPU hybrid join's optimized extraction
      // instead of the scattered per-batch path. Paid once, at build time.
      if (!perDriverCoalesced) {
        const auto tpCoalesce = std::chrono::steady_clock::now();
        boundaryStore->coalesce();
        addRuntimeStat(
            "boundaryBuildCoalesceNanos",
            RuntimeCounter(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - tpCoalesce)
                    .count(),
                RuntimeCounter::Unit::kNanos));
      }
    }
    // The D2D copies and offset rebases above read every input's device
    // buffer on the build stream, asynchronously. Releasing the inputs here
    // frees those buffers on the inputs' OWN streams, which know nothing of
    // the pending reads: the pool hands the memory to a concurrent driver
    // (or returns it to the driver), and a still-queued copy reads freed
    // memory (cudaErrorIllegalAddress; seen with 150M-row string-heavy
    // builds at >=1M-row batches, 2026-09-07). Drain the build stream first.
    stream.sync();
    inputs_.clear();

    // Build-time id encoding (CPU parity): the rows' hidden __rowid field
    // becomes (driver chunk << 48 | local row), so a survivor's gathered id
    // addresses its per-driver container directly.
    if (perDriverCoalesced && firstRowStore->rowIdField() >= 0) {
      rowIdFieldOffset = fields[firstRowStore->rowIdField()].offset;
      rowIdFieldIndex = firstRowStore->rowIdField();
      int64_t start = 0;
      for (size_t k = 0; k < chunkRows.size(); k++) {
        rewriteRowIdField(
            static_cast<uint8_t*>(rowBuffer.data()),
            start,
            chunkRows[k],
            rowWidth,
            rowIdFieldOffset,
            static_cast<uint64_t>(k) << MultiBoundaryHostStore::kLocalBits,
            stream.get());
        start += chunkRows[k];
      }
      VELOX_CHECK_EQ(start, numRows);
    }

    // Upload field descriptors
    fieldsBuffer = rmm::device_buffer(
        fields.data(), fields.size() * sizeof(FieldDesc), stream);

    // RowStoreVector path: keys are embedded in rows, need to extract.
    auto rightKeys = joinNode_->rightKeys();
    auto rightType = joinNode_->sources()[1]->outputType();
    std::vector<cudf::size_type> keyColIndices;
    buildFieldNames = firstRowStore->fieldNames();
    if (boundaryBuild) {
      // Keys-only layout: field k IS rightKeys[k] (CudfFromVelox packed the
      // key columns in join-key order), so the key indices are simply 0..K-1
      // — NOT the child indices in rightType.
      VELOX_CHECK_EQ(
          fields.size(),
          rightKeys.size(),
          "boundary-hybrid build: keys-only layout width mismatch");
      for (size_t k = 0; k < rightKeys.size(); k++) {
        keyColIndices.push_back(static_cast<cudf::size_type>(k));
      }
    } else if (!buildFieldNames.empty()) {
      // Pruned subset pack: resolve keys BY NAME against the store's own
      // field names (channel indices of the full type do not apply).
      for (auto& k : rightKeys) {
        const auto fi = firstRowStore->fieldIndexOf(k->name());
        VELOX_CHECK_GE(
            fi, 0, "row build: key '{}' not in pruned pack", k->name());
        keyColIndices.push_back(static_cast<cudf::size_type>(fi));
      }
    } else {
      for (auto& k : rightKeys) {
        keyColIndices.push_back(
            static_cast<cudf::size_type>(rightType->getChildIdx(k->name())));
      }
    }

    GpuFixedRowStore tmpStore;
    tmpStore.row_buffer = static_cast<uint8_t*>(rowBuffer.data());
    tmpStore.row_width = rowWidth;
    tmpStore.num_rows = numRows;
    tmpStore.num_fields = fields.size();
    tmpStore.fields = static_cast<const FieldDesc*>(fieldsBuffer.data());

    matcherBuildBegin();
    if (useRowTable) {
      // Row-native matcher: chained multimap straight over the key rows.
      // No extract_keys, no cudf::hash_join.
      buildRowTable(tmpStore, fields, keyColIndices);
    } else {
      std::vector<cudf::column_view> keyViews;
      extractKeyColumns(
          tmpStore, fields, keyColIndices, numRows, stream,
          keyBuffers, keyViews);

      auto keyTable = cudf::table_view(keyViews);
      hashJoin = std::make_shared<cudf::hash_join>(
          keyTable, cudf::null_equality::UNEQUAL, stream, get_temp_mr());
    }
    matcherBuildEnd();
  } else {
    // ---- CudfVector path: concatenate + transpose ----
    // Per-phase GPU timing (VELOX_CUDF_BUILD_PROFILE): stamp the stream at each phase
    // boundary; one sync at the end reads all deltas. Answers "where does the
    // build wall go" -- concat vs transpose(all cols) vs key-extract vs map-build.
    const bool profBuild = (std::getenv("VELOX_CUDF_BUILD_PROFILE") != nullptr);
    cudaEvent_t pe[6];
    if (profBuild) {
      for (auto& e : pe) {
        cudaEventCreate(&e);
      }
    }
    auto stamp = [&](int i) {
      if (profBuild) {
        cudaEventRecord(pe[i], stream.get());
      }
    };
    stamp(0);

    auto buildType = joinNode_->sources()[1]->outputType();
    std::vector<CudfVectorPtr> cudfInputs;
    for (auto& inp : inputs_) {
      auto cv = std::dynamic_pointer_cast<CudfVector>(inp);
      VELOX_CHECK_NOT_NULL(cv);
      cudfInputs.push_back(std::move(cv));
    }
    inputs_.clear();

    auto concatenated = getConcatenatedTable(
        std::move(cudfInputs), buildType, stream, get_output_mr());
    VELOX_CHECK_NOT_NULL(concatenated);
    auto buildView = concatenated->view();
    numRows = buildView.num_rows();
    stamp(1);

    // Identify key columns (composite keys supported)
    auto rightKeys = joinNode_->rightKeys();
    auto rightType = joinNode_->sources()[1]->outputType();
    std::vector<cudf::size_type> keyColIndices;
    for (auto& k : rightKeys) {
      keyColIndices.push_back(
          static_cast<cudf::size_type>(rightType->getChildIdx(k->name())));
    }

      auto [f, rw] = computeRowLayoutFromTable(buildView);
      fields = std::move(f);
      rowWidth = rw;

      int64_t rowBytes = numRows * rowWidth;
      rowBuffer = rmm::device_buffer(rowBytes, stream);

      buildCharsBuffer = transposeToRows(
          buildView, fields, rowWidth,
          static_cast<uint8_t*>(rowBuffer.data()), stream.get());
      stamp(2);

      fieldsBuffer = rmm::device_buffer(
          fields.data(), fields.size() * sizeof(FieldDesc), stream);

      // Extract keys from rows for hash table construction
      GpuFixedRowStore tmpStore;
      tmpStore.row_buffer = static_cast<uint8_t*>(rowBuffer.data());
      tmpStore.row_width = rowWidth;
      tmpStore.num_rows = numRows;
      tmpStore.num_fields = fields.size();
      tmpStore.fields = static_cast<const FieldDesc*>(fieldsBuffer.data());

      if (useRowTable) {
        // Row-native matcher: build straight from the transposed row store;
        // no key extraction, no cudf::hash_join.
        matcherBuildBegin();
        buildRowTable(tmpStore, fields, keyColIndices);
        matcherBuildEnd();
        stamp(3);
        stamp(4);
        stamp(5);
      } else {
        matcherBuildBegin();
        std::vector<cudf::column_view> keyViews;
        extractKeyColumns(
            tmpStore, fields, keyColIndices, numRows, stream,
            keyBuffers, keyViews);
        stamp(3);

        auto keyTable = cudf::table_view(keyViews);
        hashJoin = std::make_shared<cudf::hash_join>(
            keyTable, cudf::null_equality::UNEQUAL, stream, get_temp_mr());
        matcherBuildEnd();
        stamp(4);
        stamp(5);
      }
    if (profBuild) {
      cudaEventSynchronize(pe[5]);
      float tConcat = 0, tTranspose = 0, tExtract = 0, tHashJoin = 0, tFused = 0;
      cudaEventElapsedTime(&tConcat, pe[0], pe[1]);
      cudaEventElapsedTime(&tTranspose, pe[1], pe[2]);
      cudaEventElapsedTime(&tExtract, pe[2], pe[3]);
      cudaEventElapsedTime(&tHashJoin, pe[3], pe[4]);
      cudaEventElapsedTime(&tFused, pe[4], pe[5]);
      fprintf(
          stderr,
          "[BUILD_PROFILE] nRows=%ld cols=%d rowWidth=%d "
          "| concat=%.2f transpose=%.2f extractKeys=%.2f "
          "hashJoin=%.2f (unused)=%.2f | GPUtotal=%.2f ms\n",
          (long)numRows,
          (int)fields.size(),
          (int)rowWidth,
          tConcat,
          tTranspose,
          tExtract,
          tHashJoin,
          tFused,
          tConcat + tTranspose + tExtract + tHashJoin + tFused);
      for (auto& e : pe) {
        cudaEventDestroy(e);
      }
    }
  }

  // Build GpuFixedRowStore handle
  GpuFixedRowStore gpuStore;
  gpuStore.row_buffer = static_cast<uint8_t*>(rowBuffer.data());
  gpuStore.row_width = rowWidth;
  gpuStore.num_rows = numRows;
  gpuStore.num_fields = fields.size();
  gpuStore.fields = static_cast<const FieldDesc*>(fieldsBuffer.data());
  if (buildNullStride > 0) {
    gpuStore.null_bytes =
        static_cast<const uint8_t*>(buildNullBuffer.data());
    gpuStore.null_stride = buildNullStride;
  }
  if (buildCharsBuffer.size() > 0) {
    gpuStore.chars = static_cast<const uint8_t*>(buildCharsBuffer.data());
    gpuStore.chars_bytes = static_cast<int64_t>(buildCharsBuffer.size());
  }
  stream.sync();

  // Push to bridge
  RowHashJoinBridge::BuildData bd;
  bd.gpuRowStore = gpuStore;
  bd.rowBuffer = std::move(rowBuffer);
  bd.fieldsBuffer = std::move(fieldsBuffer);
  bd.hashJoin = std::move(hashJoin);
  bd.keyBuffers = std::move(keyBuffers);
  bd.numRows = numRows;
  bd.rowWidth = rowWidth;
  bd.hostFields = std::move(fields);
  bd.hostFieldNames = std::move(buildFieldNames);
  bd.nullBuffer = std::move(buildNullBuffer);
  bd.nullStride = buildNullStride;
  bd.charsBuffer = std::move(buildCharsBuffer);
  // Boundary-hybrid: hand the probe the host payload store; gpuRowStore then
  // holds keys only and is used solely for hash-table construction above.
  bd.boundaryHybrid = boundaryBuild;
  bd.hostStore = std::move(boundaryStore);
  bd.buildDeferred = buildDeferredV2;
  bd.hostMultiStore = std::move(multiStore);
  bd.buildIdsEncoded = perDriverCoalesced && rowIdFieldOffset >= 0;
  bd.rowIdFieldOffset = rowIdFieldOffset;
  bd.rowIdFieldIndex = rowIdFieldIndex;
  bd.hostStoreScattered = perDriverCoalesced;
  // Row-native matcher: hand the probe the chained multimap (device pointers
  // stay valid — rmm::device_buffer moves preserve the allocation).
  bd.hasRowTable = hasRowTable;
  bd.rowTable = rowTable;
  bd.rowTableHeads = std::move(rowTableHeads);
  bd.rowTableNextFp = std::move(rowTableNextFp);
  bd.rowTablePackedKeys = std::move(rowTablePackedKeys);
  if (joinNode_->joinType() != core::JoinType::kInner) {
    VELOX_CHECK(
        hasRowTable && !boundaryBuild && !buildDeferredV2,
        "row join: a {} join needs the row-native table and an eager build",
        core::JoinTypeName::toName(joinNode_->joinType()));
  }
  if (rowJoinEmitsBuildRows(joinNode_->joinType())) {
    // One byte per build row for the probe drivers to mark matches in.
    // Zeroed and drained here: the probes write it on their own streams.
    bd.buildMatched = rmm::device_buffer(
        static_cast<size_t>(std::max<int64_t>(numRows, 1)), stream);
    cudaMemsetAsync(
        bd.buildMatched.data(), 0, bd.buildMatched.size(), stream.get());
    stream.sync();
  }

  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto rowBridge = std::dynamic_pointer_cast<RowHashJoinBridge>(joinBridge);
  VELOX_CHECK_NOT_NULL(rowBridge);
  rowBridge->setBuildStream(stream);
  rowBridge->setBuildData(std::make_shared<RowHashJoinBridge::BuildData>(std::move(bd)));
}

exec::BlockingReason RowHashJoinBuild::isBlocked(ContinueFuture* future) {
  if (!future_.valid()) {
    return exec::BlockingReason::kNotBlocked;
  }
  *future = std::move(future_);
  return exec::BlockingReason::kWaitForJoinBuild;
}

bool RowHashJoinBuild::isFinished() {
  return !future_.valid() && noMoreInput_;
}

// ============================================================================
// RowHashJoinProbe
// ============================================================================

bool rowJoinSupported(const core::HashJoinNode& node) {
  if (node.filter() != nullptr) {
    return false;
  }
  const auto type = node.joinType();
  if (type == core::JoinType::kInner) {
    return true;
  }
  const auto& cfg = CudfConfig::getInstance();
  if (!cfg.benchmarkRowTable || !cfg.benchmarkRowJoinTypes) {
    return false;
  }
  if (type != core::JoinType::kLeftSemiFilter &&
      type != core::JoinType::kAnti &&
      type != core::JoinType::kRightSemiFilter &&
      type != core::JoinType::kRight) {
    return false;
  }
  // The non-inner types run on the row-native table only: integer keys of 4
  // or 8 bytes, at most kRowTableMaxKeys of them. Anything else stays with
  // the cuDF join, which handled these joins before.
  if (node.leftKeys().size() > static_cast<size_t>(kRowTableMaxKeys)) {
    return false;
  }
  auto fixedIntKey = [](const core::FieldAccessTypedExprPtr& key) {
    const auto kind = key->type()->kind();
    return kind == TypeKind::INTEGER || kind == TypeKind::BIGINT;
  };
  for (const auto& key : node.leftKeys()) {
    if (!fixedIntKey(key)) {
      return false;
    }
  }
  for (const auto& key : node.rightKeys()) {
    if (!fixedIntKey(key)) {
      return false;
    }
  }
  return true;
}

RowHashJoinProbe::RowHashJoinProbe(
    int32_t operatorId,
    exec::DriverCtx* driverCtx,
    std::shared_ptr<const core::HashJoinNode> joinNode)
    : CudfOperatorBase(
          operatorId,
          driverCtx,
          joinNode->outputType(),
          joinNode->id(),
          "RowHashJoinProbe",
          nvtx3::rgb{184, 134, 11}, // Dark Goldenrod
          NvtxMethodFlag::kAll,
          std::nullopt,
          joinNode),
      joinNode_(joinNode) {
  joinType_ = joinNode_->joinType();
  probeOnlyOutput_ = joinType_ == core::JoinType::kLeftSemiFilter ||
      joinType_ == core::JoinType::kAnti;
  trackBuildMatches_ = rowJoinEmitsBuildRows(joinType_);
  // Resolve key column indices
  auto leftType = joinNode_->sources()[0]->outputType();
  auto leftKeys = joinNode_->leftKeys();
  for (auto& key : leftKeys) {
    leftKeyIndices_.push_back(
        static_cast<cudf::size_type>(leftType->getChildIdx(key->name())));
  }

  // Resolve which columns to gather and their output positions
  auto outputType = joinNode_->outputType();
  auto rightType = joinNode_->sources()[1]->outputType();

  for (int i = 0; i < outputType->size(); i++) {
    auto name = outputType->nameOf(i);
    auto leftIdx = leftType->getChildIdxIfExists(name);
    if (leftIdx.has_value()) {
      leftColumnIndicesToGather_.push_back(
          static_cast<cudf::size_type>(leftIdx.value()));
      leftColumnOutputIndices_.push_back(i);
    } else {
      auto rightIdx = rightType->getChildIdx(name);
      rightColumnIndicesToGather_.push_back(
          static_cast<cudf::size_type>(rightIdx));
      rightColumnOutputIndices_.push_back(i);
    }
  }
}

bool RowHashJoinProbe::needsInput() const {
  return !noMoreInput_ && !finished_ && input_ == nullptr;
}

exec::BlockingReason RowHashJoinProbe::isBlocked(ContinueFuture* future) {
  if (buildData_) {
    if (future_.valid()) {
      // RIGHT SEMI / RIGHT OUTER: wait at the end-of-probe barrier until
      // the last probe driver has arrived (doNoMoreInput).
      *future = std::move(future_);
      return exec::BlockingReason::kWaitForJoinProbe;
    }
    return exec::BlockingReason::kNotBlocked;
  }

  auto joinBridge = operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId());
  auto rowBridge = std::dynamic_pointer_cast<RowHashJoinBridge>(joinBridge);
  VELOX_CHECK_NOT_NULL(rowBridge);

  auto data = rowBridge->dataOrFuture(future);
  if (data) {
    buildData_ = std::move(data);
    buildStream_ = rowBridge->getBuildStream();
    return exec::BlockingReason::kNotBlocked;
  }
  return exec::BlockingReason::kWaitForJoinBuild;
}

void RowHashJoinProbe::doAddInput(RowVectorPtr input) {
  input_ = std::move(input);
}

RowVectorPtr RowHashJoinProbe::doGetOutput() {
  // End-of-probe pass (RIGHT SEMI / RIGHT OUTER): with no input left, the
  // last probe driver emits the selected build rows. It runs through the
  // same layout, gather and emit code as a probe batch, with no probe side.
  bool finalPass = false;
  if (!input_) {
    if (noMoreInput_) {
      if (trackBuildMatches_ && lastProbeDriver_ && !finalDone_) {
        finalPass = true;
      } else {
        finished_ = true;
      }
    }
    if (!finalPass) {
      return nullptr;
    }
  }

  // Host-side phase timers (2026-10-05: always emitted -- CPU timestamps only, no extra syncs; before, only under
  // benchmarkLogGatherTime, which also adds a stream sync after the gather):
  // prep (input/layout) -> matcher (incl. count readback) -> gather (incl.
  // string compaction + sync) -> output construction (row store or
  // row->col + strings column). Sum == this call's wall.
  const auto tpEnter = std::chrono::steady_clock::now();
  auto hostNanos = [](auto a, auto b) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };

  // Timeline logging
  const bool logTimeline = CudfConfig::getInstance().benchmarkLogTimeline;
  const auto driverId = operatorCtx_->driverCtx()->driverId;
  const auto pipelineId = operatorCtx_->driverCtx()->pipelineId;
  auto timeNow = []() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  if (logTimeline && driverId == 0) {
    printf("OPTRACE %lld d0 p%d RowJoinProbe start %lld\n",
           (long long)timeNow(), pipelineId,
           (long long)(input_ ? input_->size() : 0));
  }

  VELOX_CHECK_NOT_NULL(buildData_);
  auto& bd = *buildData_;

  if (bd.numRows == 0 && joinType_ != core::JoinType::kAnti) {
    // Empty build: inner, semi and right joins yield nothing. Consume the
    // batch. (ANTI keeps every probe row and takes the regular path.)
    input_.reset();
    finalDone_ = true;
    finished_ = noMoreInput_;
    return nullptr;
  }

  // ---- Boundary-hybrid probe path ----
  // Keys-only input + host-retained payload: GPU does keys-in / id-pairs-out
  // only; the output RowVector is materialized on the CPU. See
  // boundaryProbe() for the full flow.
  if (bd.boundaryHybrid && bd.numRows > 0) {
    VELOX_CHECK(
        joinType_ == core::JoinType::kInner,
        "boundary-hybrid probe: inner joins only");
    auto boundaryInput = std::dynamic_pointer_cast<RowStoreVector>(input_);
    VELOX_CHECK(
        boundaryInput != nullptr && boundaryInput->boundaryKeysOnly(),
        "boundary-hybrid probe requires a keys-only RowStoreVector input "
        "with host payload attached (produced by CudfFromVelox's keys-only "
        "pinned pack)");
    auto out = boundaryProbe(boundaryInput, boundaryInput->stream());
    boundaryInput.reset();
    input_.reset();
    finished_ = noMoreInput_;
    if (logTimeline && driverId == 0) {
      printf("OPTRACE %lld d0 p%d RowJoinProbe end %lld\n",
             (long long)timeNow(), pipelineId,
             (long long)(out ? out->size() : 0));
    }
    return out;
  }

  int32_t buildRowWidth = bd.rowWidth;

  // Dual-path: detect RowStoreVector (pre-transposed) vs CudfVector (needs transpose)
  cuda::stream_ref stream{cuda::stream_ref{cudaStream_t{}}};
  int32_t probeRows = 0;
  GpuFixedRowStore probeGpuStore{};

  auto rowStoreInput = std::dynamic_pointer_cast<RowStoreVector>(input_);
  if (finalPass) {
    // ---- End-of-probe pass: no probe batch ----
    stream = lastStream_.has_value() ? *lastStream_ : acquireDedicatedStream();
    if (!initialized_ && joinType_ == core::JoinType::kRight) {
      // This driver never saw a probe batch, but the output layout below
      // still needs the probe fields' widths (they are emitted as NULL):
      // derive them from the probe type.
      auto probeType = joinNode_->sources()[0]->outputType();
      int32_t off = 0;
      for (int i = 0; i < probeType->size(); i++) {
        FieldDesc fd;
        const auto cid = veloxToCudfDataType(probeType->childAt(i)).id();
        if (cid == cudf::type_id::STRING) {
          off = alignUp(off, 8);
          fd.byte_width = kRowStrSlotBytes;
          fd.kind = kFieldString;
        } else {
          fd.byte_width = cudfTypeWidth(cid);
          fd.kind = kFieldFixed;
        }
        fd.offset = off;
        off += fd.byte_width;
        probeFields_.push_back(fd);
      }
      probeRowWidth_ = (off + 7) & ~7;
    }
  } else if (rowStoreInput) {
    // ---- Path A: RowStoreVector (already row-layout on GPU) ----
    stream = rowStoreInput->stream();
    probeRows = rowStoreInput->size();

    // Batch-level adaptive deferral: the upstream pack may switch layouts
    // mid-query (pruned-eager -> crossing-set). Detect the new signature
    // and recompute both the input capture and the output layout. The
    // switch is one-way, so this fires at most once per operator.
    if (initialized_ &&
        (rowStoreInput->rowWidth() != probeRowWidth_ ||
         rowStoreInput->fieldNames() != probeFieldNames_)) {
      initialized_ = false;
      fieldsUploaded_ = false;
      outputLayoutComputed_ = false;
      outputFields_.clear();
      outputStringFields_.clear();
      deferredOutputCols_.clear();
      deferredBuildOutputCols_.clear();
      probeGatherMappings_.clear();
      buildGatherMappings_.clear();
      outputRowIdField_ = -1;
      outputBuildRowIdField_ = -1;
      addRuntimeStat("probeLayoutSwitch", RuntimeCounter(1));
    }
    if (!initialized_) {
      probeFields_ = rowStoreInput->hostFields();
      probeRowWidth_ = rowStoreInput->rowWidth();
      // Spine deferral v2: a crossing-set input records its column names;
      // fields (incl. join keys) resolve BY NAME against them, and the
      // hidden __rowid field indexes the batch's retained host rows.
      probeFieldNames_ = rowStoreInput->fieldNames();
      if (!probeFieldNames_.empty()) {
        std::vector<cudf::size_type> remapped;
        for (const auto& key : joinNode_->leftKeys()) {
          const auto fi = rowStoreInput->fieldIndexOf(key->name());
          VELOX_CHECK_GE(
              fi, 0, "spine probe: key '{}' not in crossing set", key->name());
          remapped.push_back(static_cast<cudf::size_type>(fi));
        }
        leftKeyIndices_ = std::move(remapped);
      }
      initialized_ = true;
    }
    // Per-batch provenance (each emitted pack batch has its own store).
    probeProvStore_ = rowStoreInput->provenanceStore();
    probeRowIdField_ = rowStoreInput->rowIdField();
    if (trackBuildMatches_) {
      // The probe's rows end at a RIGHT SEMI / RIGHT OUTER join: no row
      // reference is carried past it. A RIGHT OUTER join also outputs probe
      // columns, so its input must be fully materialized (the row pack
      // never defers in front of these joins).
      VELOX_CHECK(
          joinType_ != core::JoinType::kRight || probeProvStore_ == nullptr,
          "row join: RIGHT OUTER cannot take a deferred probe input");
      probeProvStore_.reset();
      probeRowIdField_ = -1;
    }

    // Upload fields descriptor if not done
    if (!fieldsUploaded_) {
      probeFieldsBuffer_ = rmm::device_buffer(
          probeFields_.data(), probeFields_.size() * sizeof(FieldDesc), stream);
      fieldsUploaded_ = true;
    }

    probeGpuStore.row_buffer = static_cast<uint8_t*>(rowStoreInput->gpuRowData());
    probeGpuStore.row_width = probeRowWidth_;
    probeGpuStore.num_rows = probeRows;
    probeGpuStore.num_fields = probeFields_.size();
    probeGpuStore.fields = static_cast<const FieldDesc*>(probeFieldsBuffer_.data());
    if (rowStoreInput->charsBytes() > 0) {
      probeGpuStore.chars = rowStoreInput->charsData();
      probeGpuStore.chars_bytes = rowStoreInput->charsBytes();
    }

    addRuntimeStat(
        "probeTransposeSkipped",
        RuntimeCounter(static_cast<int64_t>(probeRows)));
  } else {
    // ---- Path B: CudfVector (transpose all columns to rows, extract key) ----
    auto cudfInput = std::dynamic_pointer_cast<CudfVector>(input_);
    VELOX_CHECK_NOT_NULL(cudfInput, "RowHashJoinProbe: input must be RowStoreVector or CudfVector");
    stream = cudfInput->stream();
    auto probeView = cudfInput->getTableView();
    probeRows = probeView.num_rows();
    // No provenance on a GPU-columnar input.
    probeProvStore_.reset();
    probeRowIdField_ = -1;

    if (!initialized_) {
      // Include ALL columns in row layout (key embedded)
      auto [pf, prw] = computeRowLayoutFromTable(probeView);
      probeFields_ = std::move(pf);
      probeRowWidth_ = prw;
      initialized_ = true;
    }

    int64_t probeRowBytes = (int64_t)probeRows * probeRowWidth_;
    if (probeRows > probeRowCapacity_) {
      probeRowCapacity_ = probeRows;
      probeRowBuffer_ = rmm::device_buffer(probeRowBytes, stream);
      if (!fieldsUploaded_) {
        probeFieldsBuffer_ = rmm::device_buffer(
            probeFields_.data(), probeFields_.size() * sizeof(FieldDesc), stream);
        fieldsUploaded_ = true;
      }
    }
    cudaEvent_t txStart, txEnd;
    const bool timeTx = CudfConfig::getInstance().benchmarkLogGatherTime;
    if (timeTx) {
      cudaEventCreate(&txStart);
      cudaEventCreate(&txEnd);
      cudaEventRecord(txStart, stream.get());
    }

    // Transpose ALL columns (including key) to rows
    probeCharsBuffer_ = transposeToRows(
        probeView, probeFields_, probeRowWidth_,
        static_cast<uint8_t*>(probeRowBuffer_.data()), stream.get());

    if (timeTx) {
      cudaEventRecord(txEnd, stream.get());
      cudaEventSynchronize(txEnd);
      float ms = 0;
      cudaEventElapsedTime(&ms, txStart, txEnd);
      auto nanos = static_cast<int64_t>(ms * 1e6);
      addRuntimeStat(
          "gpuTransposeWallNanos",
          RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
      addRuntimeStat(
          "gpuTransposeRows",
          RuntimeCounter(static_cast<int64_t>(probeRows)));
    }

    probeGpuStore.row_buffer = static_cast<uint8_t*>(probeRowBuffer_.data());
    probeGpuStore.row_width = probeRowWidth_;
    probeGpuStore.num_rows = probeRows;
    probeGpuStore.num_fields = probeFields_.size();
    probeGpuStore.fields = static_cast<const FieldDesc*>(probeFieldsBuffer_.data());
    if (probeCharsBuffer_.size() > 0) {
      probeGpuStore.chars =
          static_cast<const uint8_t*>(probeCharsBuffer_.data());
      probeGpuStore.chars_bytes =
          static_cast<int64_t>(probeCharsBuffer_.size());
    }
  }

  // ---- Compute output row layout (once) ----
  // Determines which fields from probe/build appear in the query output,
  // and their destination offsets. Column order matches outputType.
  // ---- Determine (once) whether this is the terminal row-mode join ----
  // (2026-10-05: resolved BEFORE the output layout, which depends on it.)
  // A probe is terminal if the operator immediately downstream in the driver
  // pipeline is NOT another RowHashJoinProbe (i.e. it's a columnar cudf op
  // such as aggregation/orderBy). Terminal probes must emit CudfVector so the
  // downstream columnar operator can consume it; chained probes emit
  // RowStoreVector so the next row-join skips the col->row transpose.
  if (emitColumnar_ < 0) {
    emitColumnar_ = 1; // default: assume terminal (safe: always consumable)
    auto* driver = operatorCtx_->driver();
    if (driver != nullptr) {
      const auto ops = driver->operators();
      // Find self, then inspect the next operator in the pipeline.
      for (size_t i = 0; i + 1 < ops.size(); i++) {
        if (ops[i] == this) {
          if (dynamic_cast<RowHashJoinProbe*>(ops[i + 1]) != nullptr ||
              dynamic_cast<RowOrderBy*>(ops[i + 1]) != nullptr ||
              (joinType_ == core::JoinType::kInner &&
               rowSortConsumesGather(
                   ops[i + 1],
                   operatorCtx_->task()->planFragment().planNode))) {
            // next op is a row-join or a row SORT (directly, or behind a
            // gather LocalPartition that passes rows through) -> keep the
            // row layout; the sort is then the chain endpoint (sort-after-
            // join reinstated 2026-09-10; cut on 08-26 as review scope).
            emitColumnar_ = 0;
          } else if (dynamic_cast<RowHashJoinBuild*>(ops[i + 1]) != nullptr) {
            // Our output is the BUILD side of a later join (bushy plan).
            // The build takes ONE layout for all its inputs, so we hand
            // over rows only when this probe can never switch to deferred
            // (deferral off); under --boundary_hybrid a build-feeding probe
            // stays columnar (deferred batches must be materialized, and
            // the adaptive switch would otherwise mix rows and columns).
            // 2026-10-05 (--build_feed_rows): rows in both cases -- deferred
            // batches are materialized INTO the rows (fillDeferredIntoRows),
            // and eager and deferred batches share one layout (matRows_).
            nextIsBuild_ = true;
            const auto& ncfg = CudfConfig::getInstance();
            matRows_ =
                ncfg.benchmarkBoundaryHybrid && ncfg.benchmarkBuildFeedRows;
            emitColumnar_ =
                (ncfg.benchmarkBoundaryHybrid && !matRows_) ? 1 : 0;
          } else if (dynamic_cast<CudfToVelox*>(ops[i + 1]) != nullptr) {
            // CPU exit: with provenance, emit a HOST RowVector directly
            // (CudfToVelox passes non-CudfVector inputs through) -- the
            // deferred payload never touches the GPU (paper case (a)).
            // --row_exit_columnar (no deferral): stay terminal-columnar --
            // rows -> cuDF columns on the GPU, CudfToVelox does the exit.
            const auto& xcfg = CudfConfig::getInstance();
            hostExit_ = !(xcfg.benchmarkRowExitColumnar &&
                          !xcfg.benchmarkBoundaryHybrid);
          }
          break;
        }
      }
    }
    if (joinType_ == core::JoinType::kRight && emitColumnar_ == 0) {
      // A RIGHT OUTER join creates NULLs (the probe fields of unmatched
      // build rows). Row consumers do not take NULL keys, so the output
      // leaves as cuDF columns with validity masks.
      emitColumnar_ = 1;
      matRows_ = false;
    }
    addRuntimeStat(
        "rowJoinEmitColumnar",
        RuntimeCounter(static_cast<int64_t>(emitColumnar_)));
    if (joinType_ != core::JoinType::kInner) {
      addRuntimeStat(
          "rowJoinNonInnerType",
          RuntimeCounter(static_cast<int64_t>(joinType_)));
    }
  }

  if (!outputLayoutComputed_) {
    auto outType = joinNode_->outputType();
    auto leftType = joinNode_->sources()[0]->outputType();
    auto rightType = joinNode_->sources()[1]->outputType();
    const auto& buildHostFields = buildData_->hostFields;

    // Per-mapping FIELD indices for the null sidecar copy (2026-08-17).
    std::vector<int32_t> pSrcField, pDstField, bSrcField, bDstField;
    int32_t dstOffset = 0;
    for (int i = 0; i < outType->size(); i++) {
      auto name = outType->nameOf(i);
      // Probe-side resolution: BY NAME against the crossing set when the
      // input is a subset pack (spine deferral v2), else by child index.
      std::optional<uint32_t> leftIdx;
      if (!probeFieldNames_.empty()) {
        for (size_t f = 0; f < probeFieldNames_.size(); f++) {
          if (probeFieldNames_[f] == name) {
            leftIdx = static_cast<uint32_t>(f);
            break;
          }
        }
        // A probe-side column NOT in the crossing set is DEFERRED: it will
        // be materialized from the provenance store, not gathered on GPU.
        if (!leftIdx.has_value() &&
            leftType->getChildIdxIfExists(name).has_value()) {
          VELOX_CHECK_NOT_NULL(
              probeProvStore_,
              "spine probe: column '{}' absent from crossing set and no "
              "provenance store",
              name);
          deferredOutputCols_.push_back(i);
          if (matRows_) {
            // Feeding a BUILD: reserve the column's slot in the output row
            // (same width/alignment the eager pack gives it); filled after
            // the host gather + upload.
            FieldDesc sfd;
            const auto cid = veloxToCudfDataType(outType->childAt(i)).id();
            if (cid == cudf::type_id::STRING) {
              dstOffset = alignUp(dstOffset, 8);
              sfd.byte_width = kRowStrSlotBytes;
              sfd.kind = kFieldString;
            } else {
              sfd.byte_width = cudfTypeWidth(cid);
              sfd.kind = kFieldFixed;
            }
            sfd.offset = dstOffset;
            outputFields_.push_back(sfd);
            dstOffset += sfd.byte_width;
            continue;
          }
          outputFields_.push_back({-1, 0, kFieldFixed}); // placeholder
          continue;
        }
      } else {
        leftIdx = leftType->getChildIdxIfExists(name);
      }
      int32_t byteWidth;
      int32_t kind;
      if (leftIdx.has_value()) {
        int srcCol = leftIdx.value();
        byteWidth = probeFields_[srcCol].byte_width;
        kind = probeFields_[srcCol].kind;
        if (kind == kFieldString) {
          dstOffset = alignUp(dstOffset, 8);
        }
        probeGatherMappings_.push_back(
            {probeFields_[srcCol].offset, dstOffset, byteWidth});
        pSrcField.push_back(srcCol);
        pDstField.push_back(i);
      } else {
        int srcCol = -1;
        if (!buildData_->hostFieldNames.empty()) {
          for (size_t f = 0; f < buildData_->hostFieldNames.size(); f++) {
            if (buildData_->hostFieldNames[f] == name) {
              srcCol = static_cast<int>(f);
              break;
            }
          }
          if (srcCol < 0 && buildData_->buildDeferred) {
            // Build-side deferred column: materialized from the build's
            // host store for survivors, never gathered on the GPU.
            deferredBuildOutputCols_.push_back(i);
            outputFields_.push_back({-1, 0, kFieldFixed}); // placeholder
            continue;
          }
          VELOX_CHECK_GE(
              srcCol, 0, "row join: output column '{}' not packed", name);
        } else {
          srcCol = rightType->getChildIdx(name);
        }
        byteWidth = buildHostFields[srcCol].byte_width;
        kind = buildHostFields[srcCol].kind;
        if (kind == kFieldString) {
          dstOffset = alignUp(dstOffset, 8);
        }
        buildGatherMappings_.push_back(
            {buildHostFields[srcCol].offset, dstOffset, byteWidth});
        bSrcField.push_back(srcCol);
        bDstField.push_back(i);
      }
      FieldDesc ofd;
      ofd.offset = dstOffset;
      ofd.byte_width = byteWidth;
      ofd.kind = kind;
      outputFields_.push_back(ofd);
      if (kind == kFieldString) {
        // Slots are copied verbatim by the gather; compactStrings then
        // relocates their bytes from the side's heap (0 = probe, 1 =
        // build) into the output heap.
        outputStringFields_.push_back(
            {dstOffset, leftIdx.has_value() ? 0 : 1});
      }
      dstOffset += byteWidth;
    }
    // Spine deferral v2: chained/materialized outputs carry the hidden
    // __rowid as an extra trailing field (gathered like any 8B field; not
    // part of outputType).
    if (probeProvStore_ != nullptr) {
      dstOffset = alignUp(dstOffset, 8);
      outputRowIdField_ = static_cast<int32_t>(outputFields_.size());
      probeGatherMappings_.push_back(
          {probeFields_[probeRowIdField_].offset, dstOffset, 8});
      pSrcField.push_back(probeRowIdField_);
      pDstField.push_back(0); // rowid is never null; bit 0 never set by it
      outputFields_.push_back({dstOffset, 8, kFieldFixed});
      dstOffset += 8;
    } else if (matRows_) {
      // Eager batch of a build-feeding join: pad where the deferred layout
      // carries the __rowid, so both layouts have the same row width (the
      // build concatenates its inputs under ONE layout).
      dstOffset = alignUp(dstOffset, 8);
      outputFields_.push_back({dstOffset, 8, kFieldFixed});
      dstOffset += 8;
    }
    if (matRows_) {
      VELOX_CHECK(
          deferredBuildOutputCols_.empty(),
          "row join feeding a build: build-side deferred columns unsupported");
    }
    // Build-side deferral (2026-09-30): the build rowRef (driver << 48 |
    // local, written into the build rows at build time) is gathered into the
    // output row like any 8 B build field, so it returns with the rows
    // through the chunked pinned exit. Was: a separate GPU gather of the
    // field for the survivors + a whole-batch D2H into a pinned id buffer.
    outputBuildRowIdField_ = -1;
    if (!deferredBuildOutputCols_.empty() && buildData_->buildIdsEncoded &&
        buildData_->hostMultiStore != nullptr) {
      dstOffset = alignUp(dstOffset, 8);
      outputBuildRowIdField_ = static_cast<int32_t>(outputFields_.size());
      buildGatherMappings_.push_back(
          {buildData_->rowIdFieldOffset, dstOffset, 8});
      bSrcField.push_back(buildData_->rowIdFieldIndex);
      bDstField.push_back(0); // rowid is never null
      outputFields_.push_back({dstOffset, 8, kFieldFixed});
      dstOffset += 8;
    }
    outputRowWidth_ = (dstOffset + 7) & ~7;
    if (!outputStringFields_.empty()) {
      outputStringFieldsBuffer_ = rmm::device_buffer(
          outputStringFields_.data(),
          outputStringFields_.size() * sizeof(StringGatherField), stream);
      std::vector<int32_t> strOffs;
      for (const auto& f : outputStringFields_) {
        strOffs.push_back(f.dst_offset);
      }
      outputStrOffsetsBuffer_ = rmm::device_buffer(
          strOffs.data(), strOffs.size() * sizeof(int32_t), stream);
    }

    // Upload field mappings to GPU (constant across all batches)
    if (!probeGatherMappings_.empty()) {
      probeGatherMappingsBuffer_ = rmm::device_buffer(
          probeGatherMappings_.data(),
          probeGatherMappings_.size() * sizeof(FieldMapping), stream);
    }
    if (!buildGatherMappings_.empty()) {
      buildGatherMappingsBuffer_ = rmm::device_buffer(
          buildGatherMappings_.data(),
          buildGatherMappings_.size() * sizeof(FieldMapping), stream);
    }
    if (!pSrcField.empty()) {
      probeGatherSrcFieldBuffer_ = rmm::device_buffer(
          pSrcField.data(), pSrcField.size() * sizeof(int32_t), stream);
      probeGatherDstFieldBuffer_ = rmm::device_buffer(
          pDstField.data(), pDstField.size() * sizeof(int32_t), stream);
    }
    if (!bSrcField.empty()) {
      buildGatherSrcFieldBuffer_ = rmm::device_buffer(
          bSrcField.data(), bSrcField.size() * sizeof(int32_t), stream);
      buildGatherDstFieldBuffer_ = rmm::device_buffer(
          bDstField.data(), bDstField.size() * sizeof(int32_t), stream);
    }
    if (joinType_ == core::JoinType::kRight) {
      // Sidecar bits of the probe-side output fields: ORed into every
      // unmatched build row of the end-of-probe pass.
      std::vector<uint8_t> pattern(
          (static_cast<size_t>(outputType_->size()) + 7) / 8, 0);
      for (const auto df : pDstField) {
        pattern[df >> 3] |= static_cast<uint8_t>(1u << (df & 7));
      }
      rightNullPattern_ =
          rmm::device_buffer(pattern.data(), pattern.size(), stream);
    }

    addRuntimeStat("outputGatherProbeFields",
        RuntimeCounter(static_cast<int64_t>(probeGatherMappings_.size())));
    addRuntimeStat("outputGatherBuildFields",
        RuntimeCounter(static_cast<int64_t>(buildGatherMappings_.size())));
    addRuntimeStat("outputRowWidthBytes",
        RuntimeCounter(static_cast<int64_t>(outputRowWidth_)));

    // Upload output field descriptors to GPU (for RowStoreVector output)
    outputFieldsBuffer_ = rmm::device_buffer(
        outputFields_.data(),
        outputFields_.size() * sizeof(FieldDesc), stream);

    outputLayoutComputed_ = true;
  }

  // ---- 2+3. MATCHER: probe keys -> (probe, build) id pair lists ----
  // Key k lives at probeFields_[leftKeyIndices_[k]] in the full row layout.
  std::vector<FieldDesc> matcherKeyDescs;
  matcherKeyDescs.reserve(leftKeyIndices_.size());
  if (!finalPass) {
    for (auto ki : leftKeyIndices_) {
      matcherKeyDescs.push_back(probeFields_[ki]);
    }
    if (trackBuildMatches_ && lastStream_.has_value() &&
        lastStream_->get() != stream.get()) {
      // A cuDF input may arrive on a different (pooled) stream per batch.
      // The marking kernels of the earlier batches are queued on the old
      // stream: drain it before it goes out of sight, so that the barrier in
      // doNoMoreInput() only has the last stream left to drain.
      lastStream_->sync();
    }
    lastStream_ = stream;
  }
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices;
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices;
  if (CudfConfig::getInstance().benchmarkPhaseTimers) {
    // --phase_timers: open the matcher phase on a drained stream.
    stream.sync();
  }
  const auto tpMatcher = std::chrono::steady_clock::now();
  // [Benchmark] --row_probe_build_stream (control): match on the shared build
  // stream, coupled to this driver's stream as in upstream CudfHashJoinProbe.
  const bool sharedProbe =
      CudfConfig::getInstance().benchmarkRowProbeBuildStream &&
      buildStream_.has_value();
  auto linkStreams = [](cuda::stream_ref from, cuda::stream_ref to) {
    // `to` does not proceed until everything queued on `from` so far is done.
    cudaEvent_t ev;
    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    cudaEventRecord(ev, from.get());
    cudaStreamWaitEvent(to.get(), ev, 0);
    cudaEventDestroy(ev); // released once the device has completed it
  };
  cuda::stream_ref matcherStream = stream;
  if (sharedProbe) {
    matcherStream = buildStream_.value();
    linkStreams(stream, matcherStream); // build stream waits for probe input
  }
  int32_t numMatches = 0;
  // Row ids the gather reads from each side. A null list means the side
  // contributes no fields to the output rows.
  const int32_t* probeIds = nullptr;
  const int32_t* buildIds = nullptr;
  if (finalPass) {
    // End-of-probe pass: the next chunk of the selected build rows (matched
    // rows for RIGHT SEMI, unmatched rows for RIGHT OUTER), at most ~1 GiB
    // of output rows per call.
    if (!finalPrepared_) {
      prepareFinalBuildRows(stream);
    }
    const int32_t cfgChunk =
        CudfConfig::getInstance().benchmarkRowJoinFinalChunkRows;
    const int64_t maxChunk = cfgChunk > 0
        ? cfgChunk
        : std::max<int64_t>(
              1, (int64_t{1} << 30) / std::max<int32_t>(outputRowWidth_, 1));
    numMatches = static_cast<int32_t>(
        std::min<int64_t>(finalRows_ - finalPos_, maxChunk));
    if (numMatches > 0) {
      buildIds =
          reinterpret_cast<const int32_t*>(finalBuildIds_->data()) + finalPos_;
    }
    finalPos_ += numMatches;
    finalDone_ = finalPos_ >= finalRows_;
  } else if (joinType_ == core::JoinType::kInner ||
             joinType_ == core::JoinType::kRight) {
    numMatches = runMatcher(
        probeGpuStore, matcherKeyDescs, probeRows, matcherStream,
        leftIndices, rightIndices);
    if (sharedProbe) {
      linkStreams(matcherStream, stream); // probe stream waits for the join
    }
    if (numMatches > 0) {
      probeIds = reinterpret_cast<const int32_t*>(leftIndices->data());
      buildIds = reinterpret_cast<const int32_t*>(rightIndices->data());
      if (trackBuildMatches_) {
        // RIGHT OUTER: remember which build rows matched.
        rowTableMarkRows(
            buildIds,
            numMatches,
            static_cast<uint8_t*>(bd.buildMatched.data()),
            stream.get());
      }
    }
  } else {
    // LEFT SEMI / ANTI / RIGHT SEMI: row-native table only, keys read from
    // the probe rows in place.
    RowKeyLayout pk{};
    pk.numKeys = static_cast<int32_t>(matcherKeyDescs.size());
    for (int k = 0; k < pk.numKeys; k++) {
      pk.offset[k] = matcherKeyDescs[k].offset;
      pk.width[k] = matcherKeyDescs[k].byte_width;
    }
    if (probeOnlyOutput_) {
      numMatches = rowTableProbeExistence(
          probeGpuStore,
          pk,
          probeRows,
          joinType_ == core::JoinType::kLeftSemiFilter,
          stream,
          leftIndices);
      if (numMatches > 0) {
        probeIds = reinterpret_cast<const int32_t*>(leftIndices->data());
      }
    } else {
      // RIGHT SEMI: mark the matching build rows; nothing is emitted per
      // batch (no pair list, no gather).
      VELOX_CHECK(bd.hasRowTable, "row join: right semi needs the row table");
      rowTableProbeMark(
          bd.rowTable,
          probeGpuStore,
          pk,
          probeRows,
          static_cast<uint8_t*>(bd.buildMatched.data()),
          stream.get());
    }
    if (CudfConfig::getInstance().benchmarkPhaseTimers) {
      stream.sync(); // --phase_timers: close the matcher phase
    }
  }
  const auto tpGather = std::chrono::steady_clock::now();

  // Batch-level adaptive deferral: only the chain's TERMINAL probe reports
  // survivors, keyed by its own join id -- the same id the spine pack
  // resolved as the chain endpoint (DeferralPlan probe-side walk). A CPU
  // exit reports 0: with direct host emission, deferring is always right.
  // Recorded before the numMatches==0 early-return so empty batches count.
  if (!trackBuildMatches_ && (emitColumnar_ == 1 || nextIsBuild_)) {
    DeferralStats::instance().recordSurvived(
        joinNode_->id(), hostExit_ ? 0 : numMatches);
  }

  // ---- 4. Row gather ----

  // Benchmark timing via cuda events
  cudaEvent_t gatherStart, gatherEnd;
  const bool timeGather = CudfConfig::getInstance().benchmarkLogGatherTime;
  if (timeGather) {
    cudaEventCreate(&gatherStart);
    cudaEventCreate(&gatherEnd);
    cudaEventRecord(gatherStart, stream.get());
  }

  if (numMatches > 0) {
    // Selective gather + concatenate: only gather columns that appear in
    // the output type, laid out in outputType column order.
    int64_t neededOutput = (int64_t)numMatches * outputRowWidth_;
    if (numMatches > gatherCapacity_) {
      gatherCapacity_ = numMatches;
      probeGatherBuffer_ = rmm::device_buffer(neededOutput, stream);
    } else if (neededOutput > static_cast<int64_t>(probeGatherBuffer_.size())) {
      probeGatherBuffer_ = rmm::device_buffer(neededOutput, stream);
    }

    // Null sidecar for the output (2026-08-17): needed iff either input
    // store carries one. Zeroed each batch; the gather ORs source bits in.
    // RIGHT OUTER, end-of-probe pass: the rows are unmatched build rows;
    // their probe fields are NULL (zeroed slots + sidecar bits).
    const bool nullProbeSide =
        finalPass && joinType_ == core::JoinType::kRight;
    if (nullProbeSide) {
      cudaMemsetAsync(
          probeGatherBuffer_.data(), 0, neededOutput, stream.get());
    }
    uint8_t* outNullBytes = nullptr;
    if (probeGpuStore.null_stride > 0 || bd.gpuRowStore.null_stride > 0 ||
        nullProbeSide) {
      outputNullStride_ =
          (static_cast<int32_t>(outputType_->size()) + 7) / 8;
      const int64_t nb =
          static_cast<int64_t>(numMatches) * outputNullStride_;
      if (nb > static_cast<int64_t>(outputNullBuffer_.size())) {
        outputNullBuffer_ = rmm::device_buffer(nb, stream);
      }
      cudaMemsetAsync(outputNullBuffer_.data(), 0, nb, stream.get());
      outNullBytes = static_cast<uint8_t*>(outputNullBuffer_.data());
    } else {
      outputNullStride_ = 0;
    }

    selectiveGatherAndConcat(
        probeGpuStore,
        probeIds,
        static_cast<const FieldMapping*>(probeGatherMappingsBuffer_.data()),
        probeIds != nullptr
            ? static_cast<int32_t>(probeGatherMappings_.size())
            : 0,
        bd.gpuRowStore,
        buildIds,
        static_cast<const FieldMapping*>(buildGatherMappingsBuffer_.data()),
        buildIds != nullptr
            ? static_cast<int32_t>(buildGatherMappings_.size())
            : 0,
        numMatches,
        outputRowWidth_,
        static_cast<uint8_t*>(probeGatherBuffer_.data()),
        stream.get(),
        static_cast<const int32_t*>(probeGatherSrcFieldBuffer_.data()),
        static_cast<const int32_t*>(probeGatherDstFieldBuffer_.data()),
        static_cast<const int32_t*>(buildGatherSrcFieldBuffer_.data()),
        static_cast<const int32_t*>(buildGatherDstFieldBuffer_.data()),
        outNullBytes,
        outputNullStride_);
    if (nullProbeSide) {
      orNullPattern(
          outNullBytes,
          numMatches,
          outputNullStride_,
          static_cast<const uint8_t*>(rightNullPattern_.data()),
          stream.get());
    }

    // ---- Out-of-line string compaction ----
    // Size pass + scan gives each output row its heap base (one sync for
    // the total), then one kernel copies the bytes and rewrites offsets.
    outputCharsBuffer_ = rmm::device_buffer{};
    if (!outputStringFields_.empty() &&
        (probeGpuStore.chars_bytes > 0 || bd.gpuRowStore.chars_bytes > 0)) {
      const size_t baseBytes =
          (static_cast<size_t>(numMatches) + 1) * sizeof(int64_t);
      if (baseBytes > outputRowBaseBuffer_.size()) {
        outputRowBaseBuffer_ = rmm::device_buffer(baseBytes, stream);
      }
      // 2026-10-05 diagnostic: host wall of the heap sizing, which reads the
      // total back with a stream sync (waits for this batch's queued GPU work).
      const auto tpLayout = std::chrono::steady_clock::now();
      const int64_t heapBytes = stringHeapLayout(
          static_cast<const uint8_t*>(probeGatherBuffer_.data()),
          numMatches,
          outputRowWidth_,
          static_cast<const int32_t*>(outputStrOffsetsBuffer_.data()),
          static_cast<int32_t>(outputStringFields_.size()),
          static_cast<int64_t*>(outputRowBaseBuffer_.data()),
          stream.get());
      addRuntimeStat(
          "probeStringLayoutNanos",
          RuntimeCounter(
              hostNanos(tpLayout, std::chrono::steady_clock::now()),
              RuntimeCounter::Unit::kNanos));
      if (heapBytes > 0) {
        outputCharsBuffer_ = rmm::device_buffer(heapBytes, stream);
        compactStrings(
            static_cast<uint8_t*>(probeGatherBuffer_.data()),
            numMatches,
            outputRowWidth_,
            static_cast<const StringGatherField*>(
                outputStringFieldsBuffer_.data()),
            static_cast<int32_t>(outputStringFields_.size()),
            probeGpuStore.chars,
            bd.gpuRowStore.chars,
            static_cast<const int64_t*>(outputRowBaseBuffer_.data()),
            static_cast<uint8_t*>(outputCharsBuffer_.data()),
            stream.get());
      }
    }
  }

  if (timeGather) {
    cudaEventRecord(gatherEnd, stream.get());
  }

  // NOTE: No stream.sync() here. The gather kernel above and the
  // input-buffer free below (rowStoreInput.reset()/input_.reset()) are ordered
  // on the same `stream`. The RMM memory resource in use (pool/async/arena/
  // managed_* — see createMemoryResource in GpuResources.cpp) is
  // stream-ordered: deallocate() returns the block to the freeing stream's
  // free list and any cross-stream reuse waits on a recorded event, so the
  // input buffer cannot be handed out until this stream's gather completes.
  // The sync is therefore redundant for correctness. We keep it only when
  // measuring gather time in isolation.
  if (sharedProbe) {
    // Control: as upstream, the build stream waits for this driver's gather.
    linkStreams(stream, buildStream_.value());
  }
  if (timeGather || CudfConfig::getInstance().benchmarkPhaseTimers) {
    stream.sync();
  }

  // Record gather time as operator stat
  if (timeGather) {
    float ms = 0;
    cudaEventSynchronize(gatherEnd);
    cudaEventElapsedTime(&ms, gatherStart, gatherEnd);
    auto nanos = static_cast<int64_t>(ms * 1e6);
    addRuntimeStat(
        "rowGatherWallNanos",
        RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
    addRuntimeStat(
        "rowGatherOutputRows",
        RuntimeCounter(static_cast<int64_t>(numMatches)));
    cudaEventDestroy(gatherStart);
    cudaEventDestroy(gatherEnd);
  }

  // Release input
  rowStoreInput.reset();
  input_.reset();
  // RIGHT SEMI / RIGHT OUTER finish only after the end-of-probe pass (the
  // last probe driver) or at the barrier (the other drivers; see the entry
  // of this function).
  finished_ = finalPass ? finalDone_ : (noMoreInput_ && !trackBuildMatches_);

  const auto tpOutput = std::chrono::steady_clock::now();
  struct PhaseReport {
    RowHashJoinProbe* op;
    bool on;
    std::chrono::steady_clock::time_point e, m, g, o;
    decltype(hostNanos) f;
    ~PhaseReport() {
      if (!on) return;
      auto now = std::chrono::steady_clock::now();
      op->addRuntimeStat("probePrepHostNanos",
          RuntimeCounter(f(e, m), RuntimeCounter::Unit::kNanos));
      op->addRuntimeStat("probeMatcherHostNanos",
          RuntimeCounter(f(m, g), RuntimeCounter::Unit::kNanos));
      op->addRuntimeStat("probeGatherHostNanos",
          RuntimeCounter(f(g, o), RuntimeCounter::Unit::kNanos));
      op->addRuntimeStat("probeOutputHostNanos",
          RuntimeCounter(f(o, now), RuntimeCounter::Unit::kNanos));
    }
  } phaseReport{this, true, tpEnter, tpMatcher, tpGather, tpOutput,
                hostNanos};

  if (logTimeline && driverId == 0) {
    printf("OPTRACE %lld d0 p%d RowJoinProbe end %lld\n",
           (long long)timeNow(), pipelineId, (long long)numMatches);
  }

  if (numMatches == 0) {
    return nullptr;
  }

  // skip_output path: return dummy 1-row to indicate progress
  if (CudfConfig::getInstance().benchmarkSkipOutput) {
    std::vector<VectorPtr> children(outputType_->size());
    for (int i = 0; i < outputType_->size(); i++) {
      children[i] = BaseVector::createNullConstant(
          outputType_->childAt(i), 1, pool());
    }
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, 1, std::move(children));
  }

  // ---- Terminal join: transpose row buffer -> cudf columns (CudfVector) ----
  // A probe feeding a BUILD emits rows for eager batches only.
  if (emitColumnar_ == 1 ||
      (nextIsBuild_ && !matRows_ && !deferredOutputCols_.empty())) {
    if (hostExit_) {
      // CPU exit: always the host path (native rows, or pinned rows +
      // host extraction; deferred columns gathered on the host).
      return makeHostOutput(
          numMatches,
          stream,
          rightIndices ? reinterpret_cast<const int32_t*>(rightIndices->data())
                       : nullptr);
    }
    return makeColumnarOutput(numMatches, stream);
  }

  // Build-feeding join with deferred columns (--build_feed_rows): gather the
  // survivors' payload on the host, upload it and write it into the rows'
  // reserved slots; the rows then go to the build as they are.
  if (matRows_ && !deferredOutputCols_.empty()) {
    fillDeferredIntoRows(numMatches, stream);
  }

  // Normal path: return a RowStoreVector wrapping the gathered output buffer.
  // The buffer layout matches outputType column order (described by outputFields_).
  // This is structurally correct for chained joins — downstream operators
  // can consume it as RowStoreVector and index fields by outputType column order.

  // Clone the output fields buffer (each RowStoreVector needs its own copy
  // since the probe operator reuses outputFieldsBuffer_ across batches)
  rmm::device_buffer outFieldsBuf(
      outputFieldsBuffer_.data(),
      outputFieldsBuffer_.size(), stream);

  // Transfer ownership of the gathered row data to the output vector.
  // Allocate a fresh probeGatherBuffer_ for the next batch.
  rmm::device_buffer outputRowData = std::move(probeGatherBuffer_);
  gatherCapacity_ = 0;  // force realloc on next batch
  if (outputNullStride_ > 0) {
    // RowStoreVector expects the sidecar right after the rows; the gather
    // wrote it to a separate buffer, so repack (rows + nulls) for the
    // chained consumer. Only taken when a nullable column is present.
    const int64_t rb = static_cast<int64_t>(numMatches) * outputRowWidth_;
    const int64_t nb = static_cast<int64_t>(numMatches) * outputNullStride_;
    rmm::device_buffer packed(rb + nb, stream);
    cudaMemcpyAsync(packed.data(), outputRowData.data(), rb,
        cudaMemcpyDeviceToDevice, stream.get());
    cudaMemcpyAsync(static_cast<uint8_t*>(packed.data()) + rb,
        outputNullBuffer_.data(), nb, cudaMemcpyDeviceToDevice, stream.get());
    outputRowData = std::move(packed);
  }

  auto out = std::make_shared<RowStoreVector>(
      pool(),
      outputType_,
      static_cast<int64_t>(numMatches),
      std::move(outputRowData),
      std::move(outFieldsBuf),
      outputFields_,
      outputRowWidth_,
      stream);
  if (outputNullStride_ > 0) {
    out->setNullSidecar(outputNullStride_);
  }
  if (outputCharsBuffer_.size() > 0) {
    out->setCharsBuffer(std::move(outputCharsBuffer_));
    outputCharsBuffer_ = rmm::device_buffer{};
  }
  // Spine deferral v2: name the fields (deferred slots get "" so they never
  // resolve) and pass the provenance through; the __rowid rides as the
  // trailing hidden field.
  if (matRows_) {
    // Fully materialized rows for a build: every column is named and NO
    // provenance is attached (the build would take it for a deferred build
    // payload). The trailing field is the spent __rowid or the eager pad.
    std::vector<std::string> names;
    names.reserve(outputFields_.size());
    for (int i = 0; i < static_cast<int>(outputType_->size()); i++) {
      names.push_back(outputType_->nameOf(i));
    }
    names.push_back("__matpad");
    out->setFieldNames(std::move(names));
  } else if (probeProvStore_ != nullptr) {
    std::vector<std::string> names;
    names.reserve(outputFields_.size());
    for (int i = 0; i < static_cast<int>(outputType_->size()); i++) {
      names.push_back(
          outputFields_[i].offset < 0 ? std::string() : outputType_->nameOf(i));
    }
    names.push_back("__rowid");
    out->setFieldNames(std::move(names));
    out->setProvenance(probeProvStore_, outputRowIdField_);
  }
  return out;
}

// ============================================================================
// makeColumnarOutput — row->col transpose at the terminal join
// ============================================================================
// Converts the gathered fixed-stride row buffer (probeGatherBuffer_, layout
// described by outputFields_ / outputRowWidth_) into a column-major cudf::table
// wrapped in a CudfVector, so that downstream columnar cudf operators
// (aggregation, orderBy, ...) can consume it.
// ============================================================================
// makeHostOutput -- direct CPU-exit emission (spine deferral, paper case a)
// ============================================================================
// The consumer is CudfToVelox (results leave the GPU anyway): D2H the
// gathered fixed rows once, extract fields host-side, gather DEFERRED
// columns from the provenance store by the __rowid values embedded in the
// rows. Deferred payload is never uploaded.
RowVectorPtr RowHashJoinProbe::makeHostOutput(
    int32_t numMatches,
    cuda::stream_ref stream,
    const int32_t* buildIdsDev) {
  const int32_t numCols = outputType_->size();
  std::vector<VectorPtr> children(numCols);
  if (!deferredOutputCols_.empty() || !deferredBuildOutputCols_.empty()) {
    // DEFERRED exit: the GPU-side columns (+ the probe __rowid) leave as
    // rows (pinned D2H) and are extracted on the host; the probe ids are read
    // from the rows and the build ids from the matcher's index list, and the
    // deferred payloads are gathered from the retained batches (probe: this
    // batch's store; build: the merged store). (Until 2026-09-29: device
    // transpose + arrow for the GPU-side columns.)
    const bool probeDeferred = !deferredOutputCols_.empty();
    if (probeDeferred) {
      VELOX_CHECK_NOT_NULL(probeProvStore_);
    }
    const auto tpCols = std::chrono::steady_clock::now();
    // Heap + null sidecar first, then the rows (GPU-side columns + probe
    // __rowid) in pinned chunks, extracted on the host (d2hExtractRows); the
    // probe ids are read from each chunk's rows.
    const bool hasChars = outputCharsBuffer_.size() > 0;
    d2hHeapAndNulls(numMatches, stream);
    std::shared_ptr<const std::vector<uint8_t>> chars;
    if (hasChars) {
      chars = std::make_shared<const std::vector<uint8_t>>(
          std::move(hostCharsScratch_));
    }
    HostRowExtractor ex(
        pool(),
        outputType_,
        numMatches,
        outputRowWidth_,
        std::vector<FieldDesc>(
            outputFields_.begin(), outputFields_.begin() + numCols),
        std::move(chars),
        outputNullStride_,
        nullptr);
    // Row references carried in the rows: the probe __rowid and/or the
    // build rowRef, read from each chunk while it is in cache.
    const int32_t probeIdOff =
        probeDeferred ? outputFields_[outputRowIdField_].offset : -1;
    const int32_t buildIdOff = outputBuildRowIdField_ >= 0
        ? outputFields_[outputBuildRowIdField_].offset
        : -1;
    if (probeDeferred) {
      VELOX_CHECK_GE(outputRowIdField_, 0);
      materializeIds_.resize(numMatches);
    }
    if (buildIdOff >= 0) {
      buildRowRefsHost_.resize(numMatches);
    }
    std::function<void(int64_t, int64_t, const uint8_t*)> readIds;
    if (probeIdOff >= 0 || buildIdOff >= 0) {
      readIds = [this, probeIdOff, buildIdOff](
                    int64_t begin, int64_t n, const uint8_t* rows) {
        for (int64_t r = 0; r < n; r++) {
          const uint8_t* row = rows + r * outputRowWidth_;
          if (probeIdOff >= 0) {
            int64_t id;
            std::memcpy(&id, row + probeIdOff, 8);
            materializeIds_[begin + r] = static_cast<int32_t>(id);
          }
          if (buildIdOff >= 0) {
            std::memcpy(&buildRowRefsHost_[begin + r], row + buildIdOff, 8);
          }
        }
      };
    }
    d2hExtractRows(numMatches, stream, ex, readIds);
    auto gpuSide = ex.finish();
    for (int i = 0; i < numCols; i++) {
      if (gpuSide[i] != nullptr) {
        children[i] = std::move(gpuSide[i]);
      }
    }
    addRuntimeStat(
        "deferredExitColumnsNanos",
        RuntimeCounter(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tpCols)
                .count(),
            RuntimeCounter::Unit::kNanos));
    const auto tpProbe = std::chrono::steady_clock::now();
    if (probeDeferred) {
      const auto cursorFallbacks = probeProvStore_->idsForGlobalRows(
          materializeIds_.data(), numMatches, materializeRowIds_);
      if (cursorFallbacks > 0) {
        addRuntimeStat(
            "probeCursorFallbacks", RuntimeCounter(cursorFallbacks));
      }
      const auto& storeType = probeProvStore_->rowType();
      for (auto outIdx : deferredOutputCols_) {
        auto col = BaseVector::create(
            outputType_->childAt(outIdx), numMatches, pool());
        probeProvStore_->gather(
            static_cast<int32_t>(
                storeType->getChildIdx(outputType_->nameOf(outIdx))),
            materializeRowIds_,
            col,
            materializeSentinelScratch_);
        children[outIdx] = std::move(col);
      }
      addRuntimeStat(
          "probeDeferredGatherNanos",
          RuntimeCounter(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - tpProbe)
                  .count(),
              RuntimeCounter::Unit::kNanos));
    }
    if (!deferredBuildOutputCols_.empty()) {
      // Build-side deferred columns, gathered from the build's host store(s)
      // at the survivors' build row references.
      auto& bd = *buildData_;
      VELOX_CHECK(
          bd.hostStore != nullptr || bd.hostMultiStore != nullptr,
          "build-deferred exit: no build host store");
      if (bd.hostMultiStore != nullptr) {
        // 2026-09-27: first gather waits for the per-driver coalesces (kept
        // out of buildDeferredGatherNanos).
        const auto waited = bd.hostMultiStore->ensureReady();
        if (waited > 0) {
          addRuntimeStat(
              "buildCoalesceWaitNanos",
              RuntimeCounter(waited, RuntimeCounter::Unit::kNanos));
        }
        if (bd.hostMultiStore->claimCoalesceReport()) {
          addRuntimeStat(
              "buildCoalesceNanos",
              RuntimeCounter(
                  bd.hostMultiStore->coalesceNanos(),
                  RuntimeCounter::Unit::kNanos));
        }
      }
      const auto tpBuild = std::chrono::steady_clock::now();
      const uint64_t* encodedHost = nullptr;
      if (outputBuildRowIdField_ >= 0) {
        // Per-driver coalesced stores: the rowRefs (driver << 48 | local)
        // came back inside the rows (read per chunk above).
        encodedHost = buildRowRefsHost_.data();
      } else {
        // Single build store (a finalizing driver without its own retained
        // input): the matcher's global build row ids, read back separately.
        VELOX_CHECK_NOT_NULL(
            buildIdsDev, "build-deferred exit needs build ids");
        boundaryBuildIds_.ensure(numMatches);
        cudaMemcpyAsync(
            boundaryBuildIds_.data,
            buildIdsDev,
            static_cast<size_t>(numMatches) * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream.get());
        stream.sync();
      }
      // Separate id read-back (single-store fallback only; 0 when the
      // rowRefs came back inside the rows).
      addRuntimeStat(
          "buildIdsFetchNanos",
          RuntimeCounter(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - tpBuild)
                  .count(),
              RuntimeCounter::Unit::kNanos));
      const bool buildScattered = bd.hostStoreScattered;
      if (bd.hostMultiStore == nullptr && buildScattered) {
        bd.hostStore->idsForGlobalRows(
            boundaryBuildIds_.data, numMatches, boundaryBuildRowIds_);
      }
      const auto& bType = bd.hostMultiStore != nullptr
          ? bd.hostMultiStore->rowType()
          : bd.hostStore->rowType();
      for (auto outIdx : deferredBuildOutputCols_) {
        auto col = BaseVector::create(
            outputType_->childAt(outIdx), numMatches, pool());
        const auto childIdx = static_cast<int32_t>(
            bType->getChildIdx(outputType_->nameOf(outIdx)));
        if (bd.hostMultiStore != nullptr && encodedHost != nullptr) {
          bd.hostMultiStore->gatherEncoded(
              childIdx,
              encodedHost,
              numMatches,
              col,
              boundarySentinelScratch_,
              boundaryBuildRowIds_);
        } else if (bd.hostMultiStore != nullptr) {
          bd.hostMultiStore->gather(
              childIdx,
              boundaryBuildIds_.data,
              numMatches,
              col,
              boundarySentinelScratch_,
              boundaryBuildRowIds_);
        } else if (buildScattered) {
          bd.hostStore->gather(
              childIdx, boundaryBuildRowIds_, col, boundarySentinelScratch_);
        } else {
          bd.hostStore->gatherCoalesced(
              childIdx,
              boundaryBuildIds_.data,
              numMatches,
              col,
              boundarySentinelScratch_,
              boundaryBuildRowIds_);
        }
        children[outIdx] = std::move(col);
      }
      addRuntimeStat(
          "buildDeferredGatherNanos",
          RuntimeCounter(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - tpBuild)
                  .count(),
              RuntimeCounter::Unit::kNanos));
    }
    outputCharsBuffer_ = rmm::device_buffer{};
    addRuntimeStat(
        "hostExitRows", RuntimeCounter(static_cast<int64_t>(numMatches)));
    addRuntimeStat(
        "deferredMaterializeRows",
        RuntimeCounter(static_cast<int64_t>(numMatches)));
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, numMatches, std::move(children));
  }

  // EAGER exit: rows. D2H the string heap and null sidecar, then either the
  // whole row buffer (native: handed over as-is) or the rows in fixed chunks
  // extracted on the host (d2hExtractRows). Bracketed so the exit's transfer
  // wall is reported like the ingest's H2D.
  const auto tpExitD2H = std::chrono::steady_clock::now();
  const int64_t rowsBytes =
      static_cast<int64_t>(numMatches) * outputRowWidth_;
  const bool native = CudfConfig::getInstance().benchmarkRowOutputNative;
  if (native) {
    hostRowsScratch_.resize(rowsBytes);
    cudaMemcpyAsync(
        hostRowsScratch_.data(),
        probeGatherBuffer_.data(),
        rowsBytes,
        cudaMemcpyDeviceToHost,
        stream.get());
  }
  const bool hasChars = outputCharsBuffer_.size() > 0;
  d2hHeapAndNulls(numMatches, stream);
  addRuntimeStat(
      "probeExitD2HNanos",
      RuntimeCounter(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - tpExitD2H).count(),
          RuntimeCounter::Unit::kNanos));
  const auto tpFree = std::chrono::steady_clock::now();
  std::vector<FieldDesc> fields(
      outputFields_.begin(), outputFields_.begin() + numCols);
  outputCharsBuffer_ = rmm::device_buffer{};
  addRuntimeStat(
      "hostExitFreeNanos",
      RuntimeCounter(
          static_cast<int64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - tpFree)
                  .count()),
          RuntimeCounter::Unit::kNanos));
  addRuntimeStat(
      "hostExitRows", RuntimeCounter(static_cast<int64_t>(numMatches)));
  if (native) {
    // Native row output: hand the D2H'd rows (+ heap, null sidecar) to the
    // consumer as-is. No transpose.
    addRuntimeStat(
        "hostExitNativeBytes",
        RuntimeCounter(rowsBytes, RuntimeCounter::Unit::kBytes));
    return std::make_shared<HostRowVector>(
        pool(),
        outputType_,
        numMatches,
        std::move(hostRowsScratch_),
        outputRowWidth_,
        std::move(fields),
        std::make_shared<const std::vector<uint8_t>>(
            hasChars ? std::move(hostCharsScratch_) : std::vector<uint8_t>{}),
        outputNullStride_ > 0 ? std::move(hostNullsScratch_)
                              : std::vector<uint8_t>{},
        outputNullStride_);
  }
  // Host extraction; string views point into this batch's heap, which the
  // string columns co-own.
  // 2026-10-05 diagnostic timers (host wall, no syncs): extractor setup
  // (output vector allocation), the whole chunked D2H + extraction loop, and
  // finish + RowVector construction.
  auto nanosSince = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  const auto tpSetup = std::chrono::steady_clock::now();
  std::shared_ptr<const std::vector<uint8_t>> chars;
  if (hasChars) {
    chars = std::make_shared<const std::vector<uint8_t>>(
        std::move(hostCharsScratch_));
  }
  HostRowExtractor ex(
      pool(),
      outputType_,
      numMatches,
      outputRowWidth_,
      std::move(fields),
      std::move(chars),
      outputNullStride_,
      nullptr);
  addRuntimeStat(
      "hostExitSetupNanos",
      RuntimeCounter(nanosSince(tpSetup), RuntimeCounter::Unit::kNanos));
  const auto tpLoop = std::chrono::steady_clock::now();
  d2hExtractRows(numMatches, stream, ex, nullptr);
  addRuntimeStat(
      "hostExitLoopNanos",
      RuntimeCounter(nanosSince(tpLoop), RuntimeCounter::Unit::kNanos));
  const auto tpFinish = std::chrono::steady_clock::now();
  auto result = std::make_shared<RowVector>(
      pool(), outputType_, nullptr, numMatches, ex.finish());
  addRuntimeStat(
      "hostExitFinishNanos",
      RuntimeCounter(nanosSince(tpFinish), RuntimeCounter::Unit::kNanos));
  return result;
}

// D2H the batch's string heap and null sidecar (pageable; one copy each) and
// wait. The rows themselves go through d2hExtractRows.
void RowHashJoinProbe::d2hHeapAndNulls(
    int32_t numMatches,
    cuda::stream_ref stream) {
  const auto tp = std::chrono::steady_clock::now();
  const bool any = outputCharsBuffer_.size() > 0 || outputNullStride_ > 0;
  if (outputCharsBuffer_.size() > 0) {
    hostCharsScratch_.resize(outputCharsBuffer_.size());
    cudaMemcpyAsync(
        hostCharsScratch_.data(),
        outputCharsBuffer_.data(),
        outputCharsBuffer_.size(),
        cudaMemcpyDeviceToHost,
        stream.get());
  }
  if (outputNullStride_ > 0) {
    hostNullsScratch_.resize(
        static_cast<int64_t>(numMatches) * outputNullStride_);
    cudaMemcpyAsync(
        hostNullsScratch_.data(),
        outputNullBuffer_.data(),
        hostNullsScratch_.size(),
        cudaMemcpyDeviceToHost,
        stream.get());
  }
  stream.sync();
  if (any) {
    // Pageable copies (plus any GPU work still queued on the stream); the
    // rows' pinned copies are reported as probeExitD2HNanos.
    addRuntimeStat(
        "probeExitHeapD2HNanos",
        RuntimeCounter(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tp)
                .count(),
            RuntimeCounter::Unit::kNanos));
  }
}

// 2026-09-29: the CPU exit's rows leave in chunks of one crossing block
// through two reused pinned buffers -- the next chunk's D2H overlaps this
// chunk's host extraction, and the pinned footprint no longer grows with the
// GPU batch (whole-batch pinned buffers cost ~8 s per driver at 5M-row
// batches). `onChunk` (optional) sees each chunk's host rows, e.g. to read
// the probe __rowid. The heap and null sidecar must already be on the host.
void RowHashJoinProbe::d2hExtractRows(
    int32_t numMatches,
    cuda::stream_ref stream,
    HostRowExtractor& ex,
    const std::function<void(int64_t, int64_t, const uint8_t*)>& onChunk) {
  // Chunk = the crossing block (--pack_block_mb, 16 MB), the unit the ingress
  // ships rows in: the same pinned footprint and copy granularity in both
  // directions, whatever the row width and the GPU batch size (a row-count
  // chunk was 2 MB for V-RD's 32 B rows and 43 MB for V-R's 332 B rows).
  // Rounded down to a multiple of 64 rows (null-word aligned chunks).
  const int64_t chunk = std::max<int64_t>(
      64,
      (CudfConfig::getInstance().benchmarkPackBlockBytes /
       std::max<int64_t>(1, outputRowWidth_)) /
          64 * 64);
  const size_t capBytes =
      static_cast<size_t>(chunk) * static_cast<size_t>(outputRowWidth_);
  hostRowsPinned_.ensure(capBytes);
  hostRowsPinned2_.ensure(capBytes);
  uint8_t* bufs[2] = {hostRowsPinned_.data, hostRowsPinned2_.data};
  const auto* src = static_cast<const uint8_t*>(probeGatherBuffer_.data());
  auto issue = [&](int64_t begin, int slot) {
    const int64_t n = std::min<int64_t>(chunk, numMatches - begin);
    cudaMemcpyAsync(
        bufs[slot],
        src + begin * outputRowWidth_,
        n * outputRowWidth_,
        cudaMemcpyDeviceToHost,
        stream.get());
  };
  const uint8_t* nulls =
      outputNullStride_ > 0 ? hostNullsScratch_.data() : nullptr;
  const int32_t threads =
      CudfConfig::getInstance().benchmarkRowHostExtractThreads;
  int64_t waitNanos = 0;
  int64_t extractNanos = 0;
  auto timedSync = [&]() {
    const auto t = std::chrono::steady_clock::now();
    stream.sync();
    waitNanos += std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - t)
                     .count();
  };
  if (numMatches > 0) {
    issue(0, 0);
    timedSync();
  }
  int slot = 0;
  for (int64_t begin = 0; begin < numMatches; begin += chunk, slot ^= 1) {
    const int64_t n = std::min<int64_t>(chunk, numMatches - begin);
    if (begin + chunk < numMatches) {
      issue(begin + chunk, slot ^ 1);
    }
    const auto t = std::chrono::steady_clock::now();
    ex.extract(
        begin,
        n,
        bufs[slot],
        nulls != nullptr ? nulls + begin * outputNullStride_ : nullptr,
        threads);
    if (onChunk) {
      onChunk(begin, n, bufs[slot]);
    }
    extractNanos += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t)
                        .count();
    if (begin + chunk < numMatches) {
      timedSync(); // the next chunk has landed
    }
  }
  addRuntimeStat(
      "probeExitD2HNanos",
      RuntimeCounter(waitNanos, RuntimeCounter::Unit::kNanos));
  addRuntimeStat(
      "hostExitExtractNanos",
      RuntimeCounter(extractNanos, RuntimeCounter::Unit::kNanos));
}

// Device transpose of the GPU-gathered output rows into cudf columns, in
// output-column order; deferred columns (offset < 0) are left nullptr for
// the caller to supply (uploaded for a GPU consumer, host-gathered for a
// CPU exit). Shared by makeColumnarOutput and makeHostOutput.
std::vector<std::unique_ptr<cudf::column>>
RowHashJoinProbe::transposeGpuOutputColumns(
    int32_t numMatches,
    cuda::stream_ref stream,
    bool withRowId) {
  const int32_t numCols = outputType_->size();
  // 2026-10-05 diagnostic: host wall of this call's parts (no added syncs):
  // transpAllocNanos (per-column device buffers), transpKernelNanos
  // (rowsToColumns launch), transpNullNanos (per-column mask + null_count,
  // which reads its result back = one GPU wait per column), transpStringNanos,
  // and transpNullCols (columns that took the null path).
  int64_t tAlloc = 0, tKernel = 0, tNull = 0, tString = 0, nNullCols = 0;
  auto tpNow = [] { return std::chrono::steady_clock::now(); };
  auto since = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  auto tp0 = tpNow();
  std::vector<std::unique_ptr<rmm::device_buffer>> colBuffers(numCols);
  std::vector<uint8_t*> fixedPtrs;
  std::vector<FieldDesc> fixedFields;
  for (int i = 0; i < numCols; i++) {
    if (outputFields_[i].kind == kFieldString ||
        outputFields_[i].offset < 0 /* deferred: materialized above */) {
      continue;
    }
    int64_t bytes = static_cast<int64_t>(numMatches) *
        outputFields_[i].byte_width;
    colBuffers[i] = std::make_unique<rmm::device_buffer>(bytes, stream);
    fixedPtrs.push_back(static_cast<uint8_t*>(colBuffers[i]->data()));
    fixedFields.push_back(outputFields_[i]);
  }

  // Scatter row buffer -> columns.
  std::unique_ptr<rmm::device_buffer> rowIdBuf;
  if (withRowId) {
    VELOX_CHECK_GE(outputRowIdField_, 0);
    rowIdBuf = std::make_unique<rmm::device_buffer>(
        static_cast<int64_t>(numMatches) * 8, stream);
    fixedPtrs.push_back(static_cast<uint8_t*>(rowIdBuf->data()));
    fixedFields.push_back(outputFields_[outputRowIdField_]);
  }
  tAlloc += since(tp0);
  tp0 = tpNow();
  if (!fixedFields.empty()) {
    rowsToColumns(
        static_cast<const uint8_t*>(probeGatherBuffer_.data()),
        fixedFields.data(),
        fixedPtrs.data(),
        static_cast<int32_t>(fixedFields.size()),
        numMatches,
        outputRowWidth_,
        stream.get());
  }

  tKernel += since(tp0);

  // 2026-10-05: size ALL string columns with one device readback
  // (stringFieldOffsetsBatch) instead of one blocking readback per string
  // column. Offsets of string column k live at strOffsBase + k * (n + 1).
  std::vector<int32_t> strColIdx;       // output column index
  std::vector<int32_t> strFieldOffs;    // its slot offset in the row
  for (int i = 0; i < numCols; i++) {
    if (outputFields_[i].offset >= 0 &&
        outputFields_[i].kind == kFieldString) {
      strColIdx.push_back(i);
      strFieldOffs.push_back(outputFields_[i].offset);
    }
  }
  std::vector<int64_t> strTotals(strColIdx.size());
  const int64_t strStride = static_cast<int64_t>(numMatches) + 1;
  if (!strColIdx.empty()) {
    const auto tpStrSize = tpNow();
    const size_t offBytes =
        strColIdx.size() * static_cast<size_t>(strStride) * sizeof(int64_t);
    if (offBytes > outputRowBaseBuffer_.size()) {
      outputRowBaseBuffer_ = rmm::device_buffer(offBytes, stream);
    }
    stringFieldOffsetsBatch(
        static_cast<const uint8_t*>(probeGatherBuffer_.data()),
        numMatches,
        outputRowWidth_,
        strFieldOffs.data(),
        static_cast<int32_t>(strFieldOffs.size()),
        static_cast<int64_t*>(outputRowBaseBuffer_.data()),
        strTotals.data(),
        stream.get());
    tString += since(tpStrSize);
  }
  int32_t strK = 0;
  // Wrap each device buffer as a cudf::column with the right type.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(numCols);
  for (int i = 0; i < numCols; i++) {
    if (outputFields_[i].offset < 0) {
      columns.push_back(nullptr); // deferred: supplied by the caller
      continue;
    }
    auto cudfType = veloxToCudfDataType(outputType_->childAt(i));
    // cuDF 26.12: null masks are cuda::device_buffer<bitmask_type>.
    auto mask = cudf::create_null_mask(
        0, cudf::mask_state::UNALLOCATED, stream, withTempMr(get_output_mr()));
    cudf::size_type nullCount = 0;
    const auto tpNull = tpNow();
    if (outputNullStride_ > 0) {
      nNullCols++;
      // Convert this column's sidecar bits into an Arrow validity mask
      // (2026-08-17 null support). UNKNOWN_NULL_COUNT defers counting.
      mask = cudf::create_null_mask(
          static_cast<cudf::size_type>(numMatches),
          cudf::mask_state::UNINITIALIZED,
          stream,
          withTempMr(get_output_mr()));
      sidecarToMask(
          static_cast<const uint8_t*>(outputNullBuffer_.data()),
          outputNullStride_,
          i,
          numMatches,
          static_cast<uint32_t*>(mask.data()),
          stream.get());
      nullCount = cudf::null_count(
          static_cast<const cudf::bitmask_type*>(mask.data()),
          0,
          static_cast<cudf::size_type>(numMatches),
          stream, tempMrs());
    }
    tNull += since(tpNull);
    const auto tpStr = tpNow();
    if (outputFields_[i].kind == kFieldString) {
      // Slots (inline or heap) -> cudf strings column: lengths, exclusive
      // scan (one sync for the total), then a byte copy per row.
      const int64_t* strOffs64 =
          static_cast<const int64_t*>(outputRowBaseBuffer_.data()) +
          strK * strStride;
      const int64_t totalChars = strTotals[strK];
      strK++;
      VELOX_CHECK_LE(
          totalChars,
          static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
          "row join: string column exceeds int32 offsets");
      auto offsetsCol = cudf::make_numeric_column(
          cudf::data_type{cudf::type_id::INT32},
          numMatches + 1,
          cudf::mask_state::UNALLOCATED,
          stream,
          withTempMr(get_output_mr()));
      rmm::device_buffer chars(totalChars, stream);
      stringFieldToChars(
          static_cast<const uint8_t*>(probeGatherBuffer_.data()),
          numMatches,
          outputRowWidth_,
          outputFields_[i].offset,
          static_cast<const uint8_t*>(outputCharsBuffer_.data()),
          strOffs64,
          offsetsCol->mutable_view().data<int32_t>(),
          static_cast<uint8_t*>(chars.data()),
          stream.get());
      columns.push_back(cudf::make_strings_column(
          numMatches,
          std::move(offsetsCol),
          std::move(chars),
          nullCount,
          std::move(mask)));
      tString += since(tpStr);
      continue;
    }
    columns.push_back(std::make_unique<cudf::column>(
        cudfType,
        static_cast<cudf::size_type>(numMatches),
        std::move(*colBuffers[i]),      // data buffer (ownership moved)
        std::move(mask),
        nullCount));
  }

  if (withRowId) {
    // The hidden __rowid as one more INT64 column (no null mask).
    columns.push_back(std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT64},
        static_cast<cudf::size_type>(numMatches),
        std::move(*rowIdBuf),
        cudf::create_null_mask(
            0, cudf::mask_state::UNALLOCATED, stream, withTempMr(get_output_mr())),
        0));
  }
  auto tstat = [&](const char* name, int64_t nanos) {
    addRuntimeStat(name, RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
  };
  tstat("transpAllocNanos", tAlloc);
  tstat("transpKernelNanos", tKernel);
  tstat("transpNullNanos", tNull);
  tstat("transpStringNanos", tString);
  addRuntimeStat("transpNullCols", RuntimeCounter(nNullCols));
  return columns;
}

// Host gather of the deferred probe columns for the survivors + upload
// (shared by the columnar hand-over and the rows-first path).
std::vector<std::unique_ptr<cudf::column>>
RowHashJoinProbe::gatherUploadDeferred(
    const int64_t* ids64,
    int32_t numMatches,
    cuda::stream_ref stream) {
  auto nanosSince = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  const auto tpHostGather = std::chrono::steady_clock::now();
  materializeIds_.resize(numMatches);
  for (int32_t i = 0; i < numMatches; i++) {
    materializeIds_[i] = static_cast<int32_t>(ids64[i]);
  }
  const auto cursorFallbacks = probeProvStore_->idsForGlobalRows(
      materializeIds_.data(), numMatches, materializeRowIds_);
  if (cursorFallbacks > 0) {
    addRuntimeStat("probeCursorFallbacks", RuntimeCounter(cursorFallbacks));
  }
  const auto& storeType = probeProvStore_->rowType();
  std::vector<VectorPtr> hostCols;
  std::vector<std::string> hostNames;
  for (auto outIdx : deferredOutputCols_) {
    const auto& name = outputType_->nameOf(outIdx);
    auto col =
        BaseVector::create(outputType_->childAt(outIdx), numMatches, pool());
    probeProvStore_->gather(
        static_cast<int32_t>(storeType->getChildIdx(name)),
        materializeRowIds_,
        col,
        materializeSentinelScratch_);
    hostCols.push_back(std::move(col));
    hostNames.push_back(name);
  }
  // Upload as one table; column order == deferredOutputCols_ order.
  std::vector<TypePtr> hostTypes;
  for (auto outIdx : deferredOutputCols_) {
    hostTypes.push_back(outputType_->childAt(outIdx));
  }
  auto hostRow = std::make_shared<RowVector>(
      pool(),
      ROW(std::move(hostNames), std::move(hostTypes)),
      nullptr,
      numMatches,
      std::move(hostCols));
  addRuntimeStat(
      "midMatGatherNanos",
      RuntimeCounter(nanosSince(tpHostGather), RuntimeCounter::Unit::kNanos));
  const auto tpUpload = std::chrono::steady_clock::now();
  auto tbl = with_arrow::toCudfTable(hostRow, pool(), stream, get_output_mr());
  auto cols = tbl->release();
  addRuntimeStat(
      "midMatUploadNanos",
      RuntimeCounter(nanosSince(tpUpload), RuntimeCounter::Unit::kNanos));
  return cols;
}

// Pinned gather + upload of the deferred columns (--deferred_pinned_upload).
// The survivors' values are gathered by the light store straight into pinned
// staging in cuDF's layout and DMA'd with truly asynchronous copies; strings
// become int32 offsets (uploaded) + bodies left in pinned memory for the
// caller to place. No Velox vectors, no Arrow export, no pageable copies, no
// size readback. The staging buffers are reused per batch: the caller syncs
// the stream (survivor-id readback) before the next gather, by which time the
// previous batch's copies have completed.
bool RowHashJoinProbe::gatherUploadDeferredPinned(
    const int64_t* ids64,
    int32_t numMatches,
    cuda::stream_ref stream,
    std::vector<DeferredUploadCol>& out) {
  if (!CudfConfig::getInstance().benchmarkDeferredPinnedUpload ||
      !probeProvStore_->rawGatherable()) {
    return false;
  }
  auto nanosSince = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  const auto tpHostGather = std::chrono::steady_clock::now();
  materializeIds_.resize(numMatches);
  for (int32_t i = 0; i < numMatches; i++) {
    materializeIds_[i] = static_cast<int32_t>(ids64[i]);
  }
  const auto cursorFallbacks = probeProvStore_->idsForGlobalRows(
      materializeIds_.data(), numMatches, materializeRowIds_);
  if (cursorFallbacks > 0) {
    addRuntimeStat("probeCursorFallbacks", RuntimeCounter(cursorFallbacks));
  }
  const auto& storeType = probeProvStore_->rowType();
  const auto& ids = materializeRowIds_;
  const auto n = numMatches;

  // Staging layout: per column its values (fixed) or int32 offsets (string),
  // each 8-byte aligned.
  const size_t k = deferredOutputCols_.size();
  std::vector<size_t> at(k);
  std::vector<int32_t> widths(k);
  std::vector<bool> isStr(k);
  size_t bytes = 0;
  for (size_t c = 0; c < k; c++) {
    const auto type = outputType_->childAt(deferredOutputCols_[c]);
    const auto cid = veloxToCudfDataType(type).id();
    isStr[c] = cid == cudf::type_id::STRING;
    widths[c] = isStr[c] ? 4 : cudfTypeWidth(cid);
    at[c] = bytes;
    bytes += (static_cast<size_t>(n) + (isStr[c] ? 1 : 0)) * widths[c];
    bytes = (bytes + 7) & ~static_cast<size_t>(7);
  }
  matStageValues_.ensure(std::max<size_t>(bytes, 64));
  uint8_t* stage = matStageValues_.data;

  // Gather: fixed values and string views + offsets.
  std::vector<int64_t> charsTotal(k, 0);
  size_t viewsNeeded = 0;
  for (size_t c = 0; c < k; c++) {
    if (isStr[c]) {
      viewsNeeded += n;
    }
  }
  if (matViews_.size() < viewsNeeded) {
    matViews_.resize(viewsNeeded);
  }
  size_t viewsAt = 0;
  std::vector<size_t> viewsBase(k, 0);
  for (size_t c = 0; c < k; c++) {
    const auto outIdx = deferredOutputCols_[c];
    const auto childIdx =
        static_cast<int32_t>(storeType->getChildIdx(outputType_->nameOf(outIdx)));
    uint8_t* dst = stage + at[c];
    bool ok = true;
    if (isStr[c]) {
      viewsBase[c] = viewsAt;
      ok = probeProvStore_->lightGatherStringViews(
          childIdx,
          ids,
          matViews_.data() + viewsAt,
          reinterpret_cast<int32_t*>(dst),
          charsTotal[c]);
      viewsAt += n;
    } else {
      switch (widths[c]) {
        case 8:
          ok = probeProvStore_->lightGatherRaw<int64_t>(
              childIdx, ids, reinterpret_cast<int64_t*>(dst));
          break;
        case 4:
          ok = probeProvStore_->lightGatherRaw<int32_t>(
              childIdx, ids, reinterpret_cast<int32_t*>(dst));
          break;
        case 2:
          ok = probeProvStore_->lightGatherRaw<int16_t>(
              childIdx, ids, reinterpret_cast<int16_t*>(dst));
          break;
        case 1:
          ok = probeProvStore_->lightGatherRaw<int8_t>(
              childIdx, ids, reinterpret_cast<int8_t*>(dst));
          break;
        default:
          ok = false;
      }
    }
    if (!ok) {
      addRuntimeStat("deferredPinnedFallback", RuntimeCounter(1));
      return false;
    }
  }
  // String bodies, all columns contiguous in the second staging buffer.
  int64_t charsAll = 0;
  for (size_t c = 0; c < k; c++) {
    charsAll += isStr[c] ? charsTotal[c] : 0;
  }
  if (charsAll > 0) {
    matStageChars_.ensure(static_cast<size_t>(charsAll));
  }
  int64_t charsAt = 0;
  std::vector<int64_t> charsBase(k, 0);
  for (size_t c = 0; c < k; c++) {
    if (!isStr[c]) {
      continue;
    }
    charsBase[c] = charsAt;
    BoundaryHostStore::lightGatherStringChars(
        matViews_.data() + viewsBase[c],
        reinterpret_cast<const int32_t*>(stage + at[c]),
        n,
        matStageChars_.data + charsAt);
    charsAt += charsTotal[c];
  }
  addRuntimeStat(
      "midMatGatherNanos",
      RuntimeCounter(nanosSince(tpHostGather), RuntimeCounter::Unit::kNanos));

  // Upload (async: pinned sources).
  const auto tpUpload = std::chrono::steady_clock::now();
  out.clear();
  out.resize(k);
  for (size_t c = 0; c < k; c++) {
    auto& col = out[c];
    col.isString = isStr[c];
    if (isStr[c]) {
      const size_t offBytes = (static_cast<size_t>(n) + 1) * sizeof(int32_t);
      col.offsets = rmm::device_buffer(offBytes, stream);
      cudaMemcpyAsync(
          col.offsets.data(),
          stage + at[c],
          offBytes,
          cudaMemcpyHostToDevice,
          stream.get());
      col.charsHost = matStageChars_.data + charsBase[c];
      col.charsBytes = charsTotal[c];
    } else {
      const size_t valBytes = static_cast<size_t>(n) * widths[c];
      col.data = rmm::device_buffer(valBytes, stream);
      cudaMemcpyAsync(
          col.data.data(),
          stage + at[c],
          valBytes,
          cudaMemcpyHostToDevice,
          stream.get());
    }
  }
  addRuntimeStat(
      "midMatUploadNanos",
      RuntimeCounter(nanosSince(tpUpload), RuntimeCounter::Unit::kNanos));
  addRuntimeStat("deferredPinnedUpload", RuntimeCounter(1));
  return true;
}

// Rows-first materialization for a join feeding a BUILD (--build_feed_rows).
// The gather already wrote the GPU-side fields (and the probe __rowid) into
// rows laid out for the build; here the survivors' deferred payload is
// gathered on the host, uploaded as columns and written into the reserved
// slots: fixed-width columns by one columns -> rows launch restricted to
// those fields, strings by appending their chars to the batch heap and
// writing their 16 B slots. No device rows -> columns step, and the build
// receives rows (no columns -> rows step either).
void RowHashJoinProbe::fillDeferredIntoRows(
    int32_t numMatches,
    cuda::stream_ref stream) {
  VELOX_CHECK_NOT_NULL(probeProvStore_);
  VELOX_CHECK_GE(outputRowIdField_, 0);
  auto nanosSince = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  auto stat = [&](const char* name, int64_t nanos) {
    addRuntimeStat(name, RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
  };
  const auto tpAll = std::chrono::steady_clock::now();
  auto* rows = static_cast<uint8_t*>(probeGatherBuffer_.data());

  // ---- 1. Survivors' row ids: __rowid field -> column -> pinned host ----
  const size_t idBytes = static_cast<size_t>(numMatches) * sizeof(int64_t);
  if (matIdsDev_.size() < idBytes) {
    matIdsDev_ = rmm::device_buffer(idBytes, stream);
  }
  {
    const FieldDesc idField = outputFields_[outputRowIdField_];
    uint8_t* idPtr = static_cast<uint8_t*>(matIdsDev_.data());
    rowsToColumns(
        rows, &idField, &idPtr, 1, numMatches, outputRowWidth_, stream.get());
  }
  matIdsPinned_.ensure(idBytes);
  cudaMemcpyAsync(
      matIdsPinned_.data,
      matIdsDev_.data(),
      idBytes,
      cudaMemcpyDeviceToHost,
      stream.get());
  stream.sync();
  stat("midMatIdD2HNanos", nanosSince(tpAll));

  // ---- 2. Host gather + upload (columns, deferredOutputCols_ order) ----
  // The previous batch's uploads can go now: its fill kernels completed
  // before the sync above.
  const int64_t* idsHost = reinterpret_cast<const int64_t*>(matIdsPinned_.data);
  if (gatherUploadDeferredPinned(idsHost, numMatches, stream, matUpload_)) {
    // ---- 3'. Pinned path: values and offsets are on the device, string
    // bodies still in pinned memory -> DMA them straight into the heap. ----
    const auto tpFill = std::chrono::steady_clock::now();
    std::vector<const uint8_t*> fixedPtrs;
    std::vector<FieldDesc> fixedFields;
    int64_t charsAll = 0;
    for (size_t k = 0; k < deferredOutputCols_.size(); k++) {
      const auto& fd = outputFields_[deferredOutputCols_[k]];
      if (matUpload_[k].isString) {
        VELOX_CHECK(fd.kind == kFieldString);
        charsAll += matUpload_[k].charsBytes;
      } else {
        VELOX_CHECK_EQ(
            static_cast<int64_t>(matUpload_[k].data.size()),
            static_cast<int64_t>(numMatches) * fd.byte_width);
        fixedPtrs.push_back(
            static_cast<const uint8_t*>(matUpload_[k].data.data()));
        fixedFields.push_back(fd);
      }
    }
    if (!fixedFields.empty()) {
      columnsToRows(
          fixedPtrs.data(),
          fixedFields.data(),
          static_cast<int32_t>(fixedFields.size()),
          numMatches,
          outputRowWidth_,
          rows,
          stream.get());
    }
    if (charsAll > 0) {
      const int64_t oldHeap = static_cast<int64_t>(outputCharsBuffer_.size());
      rmm::device_buffer heap(oldHeap + charsAll, stream);
      if (oldHeap > 0) {
        cudaMemcpyAsync(
            heap.data(),
            outputCharsBuffer_.data(),
            oldHeap,
            cudaMemcpyDeviceToDevice,
            stream.get());
      }
      int64_t base = oldHeap;
      for (size_t k = 0; k < deferredOutputCols_.size(); k++) {
        auto& col = matUpload_[k];
        if (!col.isString) {
          continue;
        }
        uint8_t* dst = static_cast<uint8_t*>(heap.data()) + base;
        if (col.charsBytes > 0) {
          cudaMemcpyAsync(
              dst,
              col.charsHost,
              col.charsBytes,
              cudaMemcpyHostToDevice,
              stream.get());
        }
        // Offsets are column-local (start at 0): bodies sit at heap + base,
        // so chars = heap + base and delta = base.
        stringsToSlots(
            col.offsets.data(),
            /*offsets_are_int64=*/false,
            dst,
            base,
            numMatches,
            rows,
            outputRowWidth_,
            outputFields_[deferredOutputCols_[k]].offset,
            stream.get());
        base += col.charsBytes;
      }
      outputCharsBuffer_ = std::move(heap);
    }
    stat("midMatFillNanos", nanosSince(tpFill));
    addRuntimeStat(
        "deferredMaterializeRows",
        RuntimeCounter(static_cast<int64_t>(numMatches)));
    addRuntimeStat("deferredMaterializeToRows", RuntimeCounter(1));
    stat("deferredMaterializeNanos", nanosSince(tpAll));
    return;
  }
  matUploadedCols_ = gatherUploadDeferred(idsHost, numMatches, stream);
  auto& cols = matUploadedCols_;

  // ---- 3. Write the uploaded columns into their slots ----
  const auto tpFill = std::chrono::steady_clock::now();
  std::vector<const uint8_t*> fixedPtrs;
  std::vector<FieldDesc> fixedFields;
  std::vector<size_t> strK;
  for (size_t k = 0; k < deferredOutputCols_.size(); k++) {
    const auto outIdx = deferredOutputCols_[k];
    const auto& fd = outputFields_[outIdx];
    const auto cv = cols[k]->view();
    VELOX_CHECK_EQ(cv.size(), numMatches);
    VELOX_CHECK(
        !cv.has_nulls(),
        "row join feeding a build: deferred column '{}' has nulls "
        "(unsupported; use --build_feed_rows=false)",
        outputType_->nameOf(outIdx));
    if (fd.kind == kFieldString) {
      VELOX_CHECK(cv.type().id() == cudf::type_id::STRING);
      strK.push_back(k);
      continue;
    }
    VELOX_CHECK_EQ(
        cudfTypeWidth(cv.type().id()),
        fd.byte_width,
        "row join feeding a build: slot width mismatch for '{}'",
        outputType_->nameOf(outIdx));
    fixedPtrs.push_back(cv.head<uint8_t>());
    fixedFields.push_back(fd);
  }
  if (!fixedFields.empty()) {
    columnsToRows(
        fixedPtrs.data(),
        fixedFields.data(),
        static_cast<int32_t>(fixedFields.size()),
        numMatches,
        outputRowWidth_,
        rows,
        stream.get());
  }
  if (!strK.empty()) {
    // One size readback for all deferred string columns.
    std::vector<StringSizeRequest> reqs(strK.size());
    for (size_t j = 0; j < strK.size(); j++) {
      const auto cv = cols[strK[j]]->view();
      cudf::strings_column_view scv(cv);
      auto offsets = scv.offsets();
      reqs[j].offsets = static_cast<const uint8_t*>(offsets.head());
      reqs[j].off64 = offsets.type().id() == cudf::type_id::INT64 ? 1 : 0;
      reqs[j].pad = 0;
      reqs[j].first = cv.offset();
      reqs[j].last = static_cast<int64_t>(cv.offset()) + cv.size();
    }
    std::vector<int64_t> firstOffs(strK.size());
    std::vector<int64_t> charBytes(strK.size());
    stringColumnSizes(
        reqs.data(),
        static_cast<int32_t>(reqs.size()),
        firstOffs.data(),
        charBytes.data(),
        stream.get());
    // New heap = [heap of the GPU-gathered string fields | deferred chars].
    // The existing slots keep their offsets (relative to the heap start).
    const int64_t oldHeap = static_cast<int64_t>(outputCharsBuffer_.size());
    int64_t total = oldHeap;
    for (auto b : charBytes) {
      total += b;
    }
    rmm::device_buffer heap(total, stream);
    if (oldHeap > 0) {
      cudaMemcpyAsync(
          heap.data(),
          outputCharsBuffer_.data(),
          oldHeap,
          cudaMemcpyDeviceToDevice,
          stream.get());
    }
    int64_t base = oldHeap;
    for (size_t j = 0; j < strK.size(); j++) {
      const auto outIdx = deferredOutputCols_[strK[j]];
      const auto cv = cols[strK[j]]->view();
      cudf::strings_column_view scv(cv);
      auto offsets = scv.offsets();
      const bool off64 = offsets.type().id() == cudf::type_id::INT64;
      const uint8_t* offBase = static_cast<const uint8_t*>(offsets.head()) +
          static_cast<int64_t>(cv.offset()) * (off64 ? 8 : 4);
      const uint8_t* chars =
          reinterpret_cast<const uint8_t*>(scv.chars_begin(stream));
      if (charBytes[j] > 0) {
        cudaMemcpyAsync(
            static_cast<uint8_t*>(heap.data()) + base,
            chars + firstOffs[j],
            charBytes[j],
            cudaMemcpyDeviceToDevice,
            stream.get());
      }
      stringsToSlots(
          offBase,
          off64,
          chars,
          base - firstOffs[j],
          numMatches,
          rows,
          outputRowWidth_,
          outputFields_[outIdx].offset,
          stream.get());
      base += charBytes[j];
    }
    outputCharsBuffer_ = std::move(heap);
  }
  stat("midMatFillNanos", nanosSince(tpFill));
  addRuntimeStat(
      "deferredMaterializeRows",
      RuntimeCounter(static_cast<int64_t>(numMatches)));
  addRuntimeStat("deferredMaterializeToRows", RuntimeCounter(1));
  stat("deferredMaterializeNanos", nanosSince(tpAll));
}

RowVectorPtr RowHashJoinProbe::makeColumnarOutput(
    int32_t numMatches,
    cuda::stream_ref stream) {
  const int32_t numCols = outputType_->size();
  VELOX_CHECK_LE(static_cast<size_t>(numCols), outputFields_.size());

  // Spine deferral v2: materialize DEFERRED probe-side columns from the
  // provenance store -- extract the hidden __rowid field of the gathered
  // rows, read the ids back, host-gather survivors, upload, and splice the
  // columns into the output table below.
  // Transpose FIRST (review round 6): the whole output row buffer, with the
  // hidden __rowid as one more column, goes rows -> columns once on the
  // device; the ids are read from that column. No separate id pass.
  const bool hasDeferred = !deferredOutputCols_.empty() && numMatches > 0;
  // 2026-10-05 diagnostic split of the mid-chain materialization (host wall,
  // no added syncs unless VELOX_DIAG_MAT_SYNC=1, which syncs before and after
  // the device transpose so the queued GPU work is not charged to the id
  // readback): midMatPreSyncNanos (GPU work queued before the transpose:
  // probe + gather), midMatTransposeNanos (rows -> columns on the device),
  // midMatIdD2HNanos, midMatGatherNanos (host gather), midMatUploadNanos
  // (Arrow + H2D).
  static const bool diagSync = [] {
    const char* v = std::getenv("VELOX_DIAG_MAT_SYNC");
    return v != nullptr && v[0] == '1';
  }();
  auto matNanos = [](std::chrono::steady_clock::time_point t) {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t)
            .count());
  };
  auto matStat = [&](const char* name, int64_t nanos) {
    addRuntimeStat(name, RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
  };
  auto tpMat = std::chrono::steady_clock::now();
  if (diagSync) {
    stream.sync();
    matStat("midMatPreSyncNanos", matNanos(tpMat));
    tpMat = std::chrono::steady_clock::now();
  }
  // [sec5.3 breakdown 2026-10-12] device time of the rows -> columns transpose
  // that feeds a columnar consumer (HashAgg), only with --log_gather_time.
  const bool timeR2C = CudfConfig::getInstance().benchmarkLogGatherTime;
  cudaEvent_t r2cBegin = nullptr, r2cEnd = nullptr;
  if (timeR2C) {
    cudaEventCreate(&r2cBegin);
    cudaEventCreate(&r2cEnd);
    cudaEventRecord(r2cBegin, stream.get());
  }
  auto columns = transposeGpuOutputColumns(numMatches, stream, hasDeferred);
  if (timeR2C) {
    cudaEventRecord(r2cEnd, stream.get());
    cudaEventSynchronize(r2cEnd);
    float ms = 0;
    cudaEventElapsedTime(&ms, r2cBegin, r2cEnd);
    addRuntimeStat(
        "rowToColDevNanos",
        RuntimeCounter(static_cast<int64_t>(ms * 1e6), RuntimeCounter::Unit::kNanos));
    cudaEventDestroy(r2cBegin);
    cudaEventDestroy(r2cEnd);
  }
  if (diagSync) {
    stream.sync();
  }
  matStat("midMatTransposeNanos", matNanos(tpMat));
  std::vector<std::unique_ptr<cudf::column>> deferredCols(numCols);
  if (hasDeferred) {
    VELOX_CHECK_NOT_NULL(probeProvStore_);
    auto tpDefer = std::chrono::steady_clock::now();
    auto rowIdCol = std::move(columns.back());
    columns.pop_back();
    std::vector<int64_t> ids64(numMatches);
    cudaMemcpyAsync(
        ids64.data(),
        rowIdCol->view().data<int64_t>(),
        static_cast<size_t>(numMatches) * sizeof(int64_t),
        cudaMemcpyDeviceToHost,
        stream.get());
    stream.sync();
    matStat("midMatIdD2HNanos", matNanos(tpDefer));
    if (gatherUploadDeferredPinned(ids64.data(), numMatches, stream, matUpload_)) {
      for (size_t k = 0; k < deferredOutputCols_.size(); k++) {
        auto& col = matUpload_[k];
        const auto outIdx = deferredOutputCols_[k];
        if (col.isString) {
          auto offsetsCol = std::make_unique<cudf::column>(
              cudf::data_type{cudf::type_id::INT32},
              static_cast<cudf::size_type>(numMatches + 1),
              std::move(col.offsets),
              cudf::create_null_mask(
                  0, cudf::mask_state::UNALLOCATED, stream, withTempMr(get_output_mr())),
              0);
          rmm::device_buffer chars(static_cast<size_t>(col.charsBytes), stream);
          if (col.charsBytes > 0) {
            cudaMemcpyAsync(
                chars.data(),
                col.charsHost,
                col.charsBytes,
                cudaMemcpyHostToDevice,
                stream.get());
          }
          deferredCols[outIdx] = cudf::make_strings_column(
              numMatches,
              std::move(offsetsCol),
              std::move(chars),
              0,
              cudf::create_null_mask(
                  0, cudf::mask_state::UNALLOCATED, stream, withTempMr(get_output_mr())));
        } else {
          deferredCols[outIdx] = std::make_unique<cudf::column>(
              veloxToCudfDataType(outputType_->childAt(outIdx)),
              static_cast<cudf::size_type>(numMatches),
              std::move(col.data),
              cudf::create_null_mask(
                  0, cudf::mask_state::UNALLOCATED, stream, withTempMr(get_output_mr())),
              0);
        }
      }
    } else {
      auto cols = gatherUploadDeferred(ids64.data(), numMatches, stream);
      for (size_t k = 0; k < deferredOutputCols_.size(); k++) {
        deferredCols[deferredOutputCols_[k]] = std::move(cols[k]);
      }
    }
    addRuntimeStat(
        "deferredMaterializeRows",
        RuntimeCounter(static_cast<int64_t>(numMatches)));
    addRuntimeStat(
        "deferredMaterializeNanos",
        RuntimeCounter(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tpDefer)
                .count(),
            RuntimeCounter::Unit::kNanos));
  }

  // Allocate one device buffer per FIXED output column and remember its
  // base ptr; string columns (2026-08-21) are materialized separately below.
  for (int i = 0; i < numCols; i++) {
    if (outputFields_[i].offset < 0) {
      VELOX_CHECK_NOT_NULL(deferredCols[i]);
      columns[i] = std::move(deferredCols[i]);
    }
  }

  auto table = std::make_unique<cudf::table>(std::move(columns));
  outputCharsBuffer_ = rmm::device_buffer{};

  // Gather buffer is consumed by the per-column copies above; force realloc.
  gatherCapacity_ = 0;
  probeGatherBuffer_ = rmm::device_buffer{};

  // NOTE: No stream.sync() here. rowsToColumns above and the
  // probeGatherBuffer_ free are ordered on the same `stream`, and the RMM
  // resource is stream-ordered (see createMemoryResource in GpuResources.cpp),
  // so the gather buffer cannot be reused until the transpose completes. The
  // returned CudfVector carries `stream`, so downstream operators observe the
  // scattered columns via the standard stream-ordered consumption contract.

  addRuntimeStat(
      "rowToColOutputRows",
      RuntimeCounter(static_cast<int64_t>(numMatches)));

  return std::make_shared<CudfVector>(
      pool(),
      outputType_,
      static_cast<vector_size_t>(numMatches),
      std::move(table),
      stream);
}

void RowHashJoinProbe::doNoMoreInput() {
  Operator::noMoreInput();
  if (!trackBuildMatches_) {
    return;
  }
  // RIGHT SEMI / RIGHT OUTER: the build rows are emitted once, after every
  // probe driver has marked its matches. Drain this driver's stream first
  // (its marking kernels may still be queued), then report to the barrier;
  // the driver that arrives last runs the end-of-probe pass in doGetOutput.
  if (lastStream_.has_value()) {
    lastStream_->sync();
  }
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<exec::Operator>> peers;
  if (!operatorCtx_->allPeersArrived(&future_, promises, peers)) {
    return;
  }
  lastProbeDriver_ = true;
  peers.clear();
  for (auto& promise : promises) {
    promise.setValue();
  }
}

// LEFT SEMI / ANTI matcher: one existence flag per probe row (the chain walk
// stops at the first match), exclusive scan, compaction into probe row ids.
// Same shape as the inner probe's count + scan + fill, with a 0/1 count and
// no build ids. One stream sync, to read the number of selected rows.
int32_t RowHashJoinProbe::rowTableProbeExistence(
    const GpuFixedRowStore& probeStore,
    const RowKeyLayout& probeKeys,
    int32_t probeRows,
    bool emitOnMatch,
    cuda::stream_ref stream,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices) {
  auto& bd = *buildData_;
  if (probeRows == 0) {
    return 0;
  }
  if (bd.numRows == 0) {
    // Empty build: no probe row has a match. SEMI never gets here (handled
    // by the caller); ANTI keeps every probe row.
    VELOX_CHECK(!emitOnMatch);
    leftIndices = std::make_unique<rmm::device_uvector<cudf::size_type>>(
        probeRows, stream, get_temp_mr());
    rowTableIota(leftIndices->data(), probeRows, stream.get());
    return probeRows;
  }
  VELOX_CHECK(
      bd.hasRowTable, "row join: semi/anti need the row-native hash table");
  ensureRowTableScratch(probeRows, stream);
  auto* flags = static_cast<int32_t*>(rowTableCounts_.data());
  auto* offsets = static_cast<int32_t*>(rowTableOffsets_.data());
  auto* total = static_cast<int32_t*>(rowTableTotal_.data());
  rowTableProbeExists(
      bd.rowTable,
      probeStore,
      probeKeys,
      probeRows,
      emitOnMatch ? 1 : 0,
      flags,
      stream.get());
  rowTableScanOffsets(
      flags,
      offsets,
      probeRows,
      rowTableScanTemp_.data(),
      rowTableScanTempBytes_,
      total,
      stream.get());
  int32_t numSelected = 0;
  cudaMemcpyAsync(
      &numSelected, total, sizeof(int32_t), cudaMemcpyDeviceToHost,
      stream.get());
  stream.sync();
  if (numSelected > 0) {
    leftIndices = std::make_unique<rmm::device_uvector<cudf::size_type>>(
        numSelected, stream, get_temp_mr());
    rowTableCompactIndices(
        flags, offsets, probeRows, leftIndices->data(), stream.get());
  }
  return numSelected;
}

void RowHashJoinProbe::ensureRowTableScratch(
    int32_t n,
    cuda::stream_ref stream) {
  if (n > rowTableProbeCapacity_) {
    rowTableProbeCapacity_ = n;
    rowTableCounts_ = rmm::device_buffer((size_t)n * sizeof(int32_t), stream);
    rowTableOffsets_ = rmm::device_buffer((size_t)n * sizeof(int32_t), stream);
    const size_t tb = rowTableScanTempBytes(n);
    if (tb > rowTableScanTempBytes_) {
      rowTableScanTempBytes_ = tb;
      rowTableScanTemp_ = rmm::device_buffer(tb, stream);
    }
  }
  if (rowTableTotal_.size() == 0) {
    rowTableTotal_ = rmm::device_buffer(sizeof(int32_t), stream);
  }
}

// End-of-probe pass of RIGHT SEMI / RIGHT OUTER. Every probe driver has
// drained its stream (doNoMoreInput), so BuildData::buildMatched is final.
// Select the build rows to emit -- marked rows for RIGHT SEMI, unmarked rows
// for RIGHT OUTER -- and compact their ids (select + scan + compaction, the
// same primitives as the semi/anti matcher, over build rows).
void RowHashJoinProbe::prepareFinalBuildRows(cuda::stream_ref stream) {
  auto& bd = *buildData_;
  finalPrepared_ = true;
  finalRows_ = 0;
  finalPos_ = 0;
  const auto n = static_cast<int32_t>(bd.numRows);
  if (n == 0) {
    return;
  }
  VELOX_CHECK_EQ(
      bd.buildMatched.size(),
      static_cast<size_t>(n),
      "row join: build published no match bytes");
  ensureRowTableScratch(n, stream);
  auto* sel = static_cast<int32_t*>(rowTableCounts_.data());
  auto* offsets = static_cast<int32_t*>(rowTableOffsets_.data());
  auto* total = static_cast<int32_t*>(rowTableTotal_.data());
  rowTableSelectFlags(
      static_cast<const uint8_t*>(bd.buildMatched.data()),
      n,
      joinType_ == core::JoinType::kRightSemiFilter ? 1 : 0,
      sel,
      stream.get());
  rowTableScanOffsets(
      sel,
      offsets,
      n,
      rowTableScanTemp_.data(),
      rowTableScanTempBytes_,
      total,
      stream.get());
  int32_t numSelected = 0;
  cudaMemcpyAsync(
      &numSelected, total, sizeof(int32_t), cudaMemcpyDeviceToHost,
      stream.get());
  stream.sync();
  if (numSelected > 0) {
    finalBuildIds_ = std::make_unique<rmm::device_uvector<cudf::size_type>>(
        numSelected, stream, get_temp_mr());
    rowTableCompactIndices(
        sel, offsets, n, finalBuildIds_->data(), stream.get());
  }
  finalRows_ = numSelected;
  addRuntimeStat("rowJoinFinalBuildRows", RuntimeCounter(numSelected));
}

bool RowHashJoinProbe::isFinished() {
  return finished_;
}

// ============================================================================
// Boundary-hybrid probe (CudfConfig::benchmarkBoundaryHybrid)
// ============================================================================
//
// The paper's §3 single-join design — hybrid layout AT the device boundary:
//   1. ONLY the probe keys crossed PCIe (keys-only RowStoreVector); the
//      payload columns of this batch are host-resident (attached batches).
//   2. Extract the key column(s) from the keys-only row store, probe the
//      build hash table on the GPU (cudf::hash_join::inner_join over the
//      keys-only build store — the build payload also never left the host).
//   3. Read back ONLY the surviving id pairs: (probe row within this batch,
//      global build row id). Pinned staging + one stream sync — the same
//      count-readback barrier the row join already pays, extended to the two
//      id arrays.
//   4. Materialize the output RowVector on the CPU: probe-side columns
//      gather from THIS batch's retained host batches (ids are batch-local
//      because we process batch-at-a-time); build-side columns gather
//      through the build's global-id -> (batchId, rowInBatch) map into the
//      build's retained batches. Both gathers run HybridContainer's
//      scattered extraction (see BoundaryHostStore.h).
//
// Boundary traffic per probe row: K key bytes H2D + 8 bytes/survivor D2H,
// versus the full-row pack's 50-100 B/row H2D — the mode's entire point.

void RowHashJoinProbe::PinnedIdBuffer::ensure(int64_t n) {
  if (n <= capacity) {
    return;
  }
  if (data != nullptr) {
    cudaFreeHost(data);
    data = nullptr;
  }
  // Grow-by-doubling: cudaHostAlloc globally serializes the driver, so
  // amortize (same rationale as the PinnedPackSlot pool).
  capacity = std::max<int64_t>(n, capacity * 2);
  cudaError_t err = cudaHostAlloc(
      reinterpret_cast<void**>(&data),
      capacity * sizeof(int32_t),
      cudaHostAllocDefault);
  VELOX_CHECK(
      err == cudaSuccess,
      "boundary-hybrid: cudaHostAlloc({} B) failed: {}",
      capacity * sizeof(int32_t),
      cudaGetErrorString(err));
}

namespace {
// Process-lifetime pool of pinned buffers (see PinnedBytes in the header).
// Mirrors CudfConversion.cpp's PinnedPackSlotPool: best fit by capacity, the
// smallest buffer when none fits (cheapest to regrow), never freed.
struct PinnedPoolBuffer {
  uint8_t* data = nullptr;
  size_t capacity = 0;
};

class PinnedBufferPool {
 public:
  static PinnedBufferPool& instance() {
    static PinnedBufferPool pool;
    return pool;
  }
  PinnedPoolBuffer* acquire(size_t hint) {
    std::lock_guard<std::mutex> lock(mutex_);
    int best = -1;
    for (int i = 0; i < static_cast<int>(free_.size()); i++) {
      if (free_[i]->capacity >= hint &&
          (best < 0 || free_[i]->capacity < free_[best]->capacity)) {
        best = i;
      }
    }
    if (best < 0 && !free_.empty()) {
      best = 0;
      for (int i = 1; i < static_cast<int>(free_.size()); i++) {
        if (free_[i]->capacity < free_[best]->capacity) {
          best = i;
        }
      }
    }
    if (best >= 0) {
      auto* b = free_[best];
      free_.erase(free_.begin() + best);
      return b;
    }
    return new PinnedPoolBuffer();
  }
  void release(PinnedPoolBuffer* b) {
    std::lock_guard<std::mutex> lock(mutex_);
    free_.push_back(b);
  }

 private:
  std::mutex mutex_;
  std::vector<PinnedPoolBuffer*> free_;
};
} // namespace

void RowHashJoinProbe::PinnedBytes::ensure(size_t bytes) {
  if (bytes <= capacity) {
    return;
  }
  auto* b = static_cast<PinnedPoolBuffer*>(slot);
  if (b == nullptr) {
    b = PinnedBufferPool::instance().acquire(bytes);
    slot = b;
  }
  if (b->capacity < bytes) {
    if (b->data != nullptr) {
      cudaFreeHost(b->data);
      b->data = nullptr;
    }
    b->capacity = std::max<size_t>(bytes, b->capacity * 2);
    const cudaError_t err = cudaHostAlloc(
        reinterpret_cast<void**>(&b->data), b->capacity, cudaHostAllocDefault);
    VELOX_CHECK(
        err == cudaSuccess,
        "row join: cudaHostAlloc({} B) failed: {}",
        b->capacity,
        cudaGetErrorString(err));
  }
  data = b->data;
  capacity = b->capacity;
}

RowHashJoinProbe::PinnedBytes::~PinnedBytes() {
  if (slot != nullptr) {
    PinnedBufferPool::instance().release(static_cast<PinnedPoolBuffer*>(slot));
  }
}

RowHashJoinProbe::PinnedIdBuffer::~PinnedIdBuffer() {
  if (data != nullptr) {
    cudaFreeHost(data);
  }
}

// ============================================================================
// Row-native matcher probe (CudfConfig::benchmarkRowTable)
// ============================================================================
// Two-pass N:M probe mirroring cudf's count+retrieve, but with the keys read
// straight from the probe ROW store and compared against the build KEY rows:
//   pass 1: per-probe-row match counts (chain walk + fingerprint verify)
//   scan  : cub exclusive sum -> per-row output offsets + total
//   pass 2: refill (probeIdx, buildIdx) at the scanned offsets
// One stream sync to read the total — the same per-batch barrier
// cudf::hash_join::inner_join pays internally to size its output.
int32_t RowHashJoinProbe::rowTableProbe(
    const GpuFixedRowStore& probeStore,
    const RowKeyLayout& probeKeys,
    int32_t probeRows,
    cuda::stream_ref stream,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>& rightIndices) {
  auto& bd = *buildData_;
  VELOX_CHECK(bd.hasRowTable, "rowTableProbe: build did not produce a table");
  if (probeRows == 0) {
    return 0;
  }

  if (probeRows > rowTableProbeCapacity_) {
    rowTableProbeCapacity_ = probeRows;
    rowTableCounts_ =
        rmm::device_buffer((size_t)probeRows * sizeof(int32_t), stream);
    rowTableOffsets_ =
        rmm::device_buffer((size_t)probeRows * sizeof(int32_t), stream);
    const size_t tb = rowTableScanTempBytes(probeRows);
    if (tb > rowTableScanTempBytes_) {
      rowTableScanTempBytes_ = tb;
      rowTableScanTemp_ = rmm::device_buffer(tb, stream);
    }
  }
  if (rowTableTotal_.size() == 0) {
    rowTableTotal_ = rmm::device_buffer(sizeof(int32_t), stream);
  }

  auto* counts = static_cast<int32_t*>(rowTableCounts_.data());
  auto* offsets = static_cast<int32_t*>(rowTableOffsets_.data());
  auto* total = static_cast<int32_t*>(rowTableTotal_.data());

  rowTableProbeCount(
      bd.rowTable, probeStore, probeKeys, probeRows, counts, stream.get());
  rowTableScanOffsets(
      counts,
      offsets,
      probeRows,
      rowTableScanTemp_.data(),
      rowTableScanTempBytes_,
      total,
      stream.get());

  int32_t numMatches = 0;
  cudaMemcpyAsync(
      &numMatches, total, sizeof(int32_t), cudaMemcpyDeviceToHost,
      stream.get());
  stream.sync();

  if (numMatches > 0) {
    leftIndices = std::make_unique<rmm::device_uvector<cudf::size_type>>(
        numMatches, stream, get_temp_mr());
    rightIndices = std::make_unique<rmm::device_uvector<cudf::size_type>>(
        numMatches, stream, get_temp_mr());
    rowTableProbeFill(
        bd.rowTable,
        probeStore,
        probeKeys,
        probeRows,
        offsets,
        leftIndices->data(),
        rightIndices->data(),
        stream.get());
  }
  return numMatches;
}

// The shared MATCHER front half of the regular and boundary probe paths:
// probe keys in, (probe, build) id pair lists out.
//   cudf arm            : extract the key column(s) from the row store, then
//                         cudf::hash_join::inner_join (cuco);
//   row arm (hasRowTable): the row-native chained multimap, probed with keys
//                         read straight from the row store — the extract_keys
//                         step does not run at all.
// keyDescs[k] locates join key k inside probeStore's rows; the two callers
// differ ONLY in how they resolve it (full layout vs keys-only layout).
int32_t RowHashJoinProbe::runMatcher(
    const GpuFixedRowStore& probeStore,
    const std::vector<FieldDesc>& keyDescs,
    int32_t probeRows,
    cuda::stream_ref stream,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices,
    std::unique_ptr<rmm::device_uvector<cudf::size_type>>& rightIndices) {
  auto& bd = *buildData_;
  const int numKeys = static_cast<int>(keyDescs.size());
  int32_t numMatches = 0;

  // Matcher-phase device timing ("matcherWallNanos"): covers extract+probe
  // for the cudf arm and count+scan+refill for the row arm — gather excluded.
  cudaEvent_t mStart, mEnd;
  const bool timeMatcher = CudfConfig::getInstance().benchmarkLogGatherTime;
  if (timeMatcher) {
    cudaEventCreate(&mStart);
    cudaEventCreate(&mEnd);
    cudaEventRecord(mStart, stream.get());
  }

  if (bd.hasRowTable) {
    RowKeyLayout pk{};
    pk.numKeys = numKeys;
    for (int k = 0; k < numKeys; k++) {
      pk.offset[k] = keyDescs[k].offset;
      pk.width[k] = keyDescs[k].byte_width;
    }
    numMatches = rowTableProbe(
        probeStore, pk, probeRows, stream, leftIndices, rightIndices);
  } else {
    if (static_cast<int>(probeKeyBuffers_.size()) != numKeys) {
      probeKeyBuffers_.clear();
      probeKeyBuffers_.resize(numKeys);
      probeKeyCapacity_ = 0;
    }
    if (probeRows > probeKeyCapacity_) {
      probeKeyCapacity_ = probeRows;
      for (int k = 0; k < numKeys; k++) {
        probeKeyBuffers_[k] = rmm::device_buffer(
            (int64_t)probeRows * keyDescs[k].byte_width, stream);
      }
    }
    std::vector<cudf::column_view> probeKeyViews;
    probeKeyViews.reserve(numKeys);
    for (int k = 0; k < numKeys; k++) {
      extractKeysFromRows(
          probeStore,
          keyDescs[k].offset,
          keyDescs[k].byte_width,
          probeKeyBuffers_[k].data(),
          stream.get());
      probeKeyViews.emplace_back(
          cudf::data_type{
              keyDescs[k].byte_width == 8 ? cudf::type_id::INT64
                                          : cudf::type_id::INT32},
          static_cast<cudf::size_type>(probeRows),
          probeKeyBuffers_[k].data(),
          nullptr,
          0);
    }

    auto probeKeyTable = cudf::table_view(probeKeyViews);
    auto [l, r] = bd.hashJoin->inner_join(
        probeKeyTable, std::nullopt, stream, tempMrs());
    leftIndices = std::move(l);
    rightIndices = std::move(r);
    numMatches = static_cast<int32_t>(leftIndices->size());
  }

  if (CudfConfig::getInstance().benchmarkPhaseTimers) {
    // --phase_timers: the pair-list fill may still be running; charge it to
    // the matcher phase (probeMatcherHostNanos), not to the gather.
    stream.sync();
  }

  if (timeMatcher) {
    cudaEventRecord(mEnd, stream.get());
    cudaEventSynchronize(mEnd);
    float mMs = 0;
    cudaEventElapsedTime(&mMs, mStart, mEnd);
    addRuntimeStat(
        "matcherWallNanos",
        RuntimeCounter(
            static_cast<int64_t>(mMs * 1e6), RuntimeCounter::Unit::kNanos));
    addRuntimeStat(
        "matcherMatches", RuntimeCounter(static_cast<int64_t>(numMatches)));
    cudaEventDestroy(mStart);
    cudaEventDestroy(mEnd);
  }
  return numMatches;
}

RowVectorPtr RowHashJoinProbe::boundaryProbe(
    const std::shared_ptr<RowStoreVector>& rowStoreInput,
    cuda::stream_ref stream) {
  auto& bd = *buildData_;
  VELOX_CHECK(
      bd.hasRowTable || bd.hashJoin != nullptr,
      "boundary-hybrid probe: build produced neither a hash_join nor a "
      "row-native table");
  // NOTE: bd.hostStore may be null when the build side was EMPTY (no host
  // batches were ever attached); every probe then yields zero matches and we
  // return before touching it. Checked below, after the zero-match exit.

  const int32_t probeRows = rowStoreInput->size();
  const auto& keyFields = rowStoreInput->hostFields(); // keys-only, key order
  const int numKeys = static_cast<int>(leftKeyIndices_.size());
  VELOX_CHECK_EQ(
      static_cast<int>(keyFields.size()),
      numKeys,
      "boundary-hybrid probe: input is not in keys-only layout");

  // ---- 1+2. MATCHER: keys in, id pairs out ----
  // Field k IS leftKeys[k] in the keys-only layout (packed in join-key
  // order), so the key descriptors are just the input's hostFields.
  GpuFixedRowStore probeStore = rowStoreInput->getGpuRowStore();
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> leftIndices;
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> rightIndices;
  int32_t numMatches = runMatcher(
      probeStore, keyFields, probeRows, stream, leftIndices, rightIndices);

  // ---- 3. Survivor-id readback: 2 * numMatches * 4 B, pinned, one sync ----
  if (numMatches > 0) {
    boundaryProbeIds_.ensure(numMatches);
    boundaryBuildIds_.ensure(numMatches);
    cudaMemcpyAsync(
        boundaryProbeIds_.data,
        leftIndices->data(),
        (size_t)numMatches * sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream.get());
    cudaMemcpyAsync(
        boundaryBuildIds_.data,
        rightIndices->data(),
        (size_t)numMatches * sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream.get());
  }
  // One barrier per batch: the row join pays an equivalent per-batch barrier
  // for its match-count readback, so this adds no extra serialization.
  const auto tpIdSync = std::chrono::steady_clock::now();
  stream.sync();
  addRuntimeStat(
      "probeExitD2HNanos",
      RuntimeCounter(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - tpIdSync).count(),
          RuntimeCounter::Unit::kNanos));

  addRuntimeStat(
      "boundaryProbeRows", RuntimeCounter(static_cast<int64_t>(probeRows)));
  addRuntimeStat(
      "boundaryMatches", RuntimeCounter(static_cast<int64_t>(numMatches)));
  addRuntimeStat(
      "boundaryIdReadbackBytes",
      RuntimeCounter(
          2LL * numMatches * sizeof(int32_t), RuntimeCounter::Unit::kBytes));

  if (numMatches == 0) {
    return nullptr;
  }
  VELOX_CHECK_NOT_NULL(
      bd.hostStore, "boundary-hybrid probe: build has no host payload store");

  auto tpGatherStart = std::chrono::steady_clock::now();

  // ---- 4a. Retain THIS batch's host payload (batch-local ids) ----
  const auto& hostBatches = rowStoreInput->boundaryHostBatches();
  VELOX_CHECK(
      !hostBatches.empty(),
      "boundary-hybrid probe: input lost its host payload");
  if (boundaryProbeStore_ == nullptr) {
    auto hostType =
        std::dynamic_pointer_cast<const RowType>(hostBatches[0]->type());
    VELOX_CHECK_NOT_NULL(hostType);
    boundaryProbeStore_ =
        std::make_unique<BoundaryHostStore>(hostType, pool());
  } else {
    boundaryProbeStore_->clearBatches(); // previous batch's payload released
  }
  for (const auto& hb : hostBatches) {
    boundaryProbeStore_->addBatch(hb);
  }
  VELOX_CHECK_EQ(
      boundaryProbeStore_->totalRows(),
      static_cast<int64_t>(probeRows),
      "boundary-hybrid probe: host retention rows != GPU key rows");

  // ---- 4b. Output column -> source mapping (once) ----
  // Every output column resolves against a retained-batch child: probe-side
  // columns (INCLUDING the key — probe side is the simplest key source, per
  // the design) from this batch's host batches, build-side columns from the
  // build's host store.
  if (!boundaryLayoutReady_) {
    const auto& probeType = boundaryProbeStore_->rowType();
    const auto& buildType = bd.hostStore->rowType();
    for (int j = 0; j < outputType_->size(); j++) {
      const auto& name = outputType_->nameOf(j);
      auto probeIdx = probeType->getChildIdxIfExists(name);
      if (probeIdx.has_value()) {
        boundaryOutFromProbe_.push_back(
            {j, static_cast<int32_t>(probeIdx.value())});
      } else {
        boundaryOutFromBuild_.push_back(
            {j, static_cast<int32_t>(buildType->getChildIdx(name))});
      }
    }
    boundaryLayoutReady_ = true;
  }

  // ---- 4c. Id decode: batch-local probe ids and global build ids become
  // scattered (batchId, rowInBatch) HybridRowIds. ----
  const bool buildScattered = bd.hostStoreScattered;
  boundaryProbeStore_->idsForGlobalRows(
      boundaryProbeIds_.data, numMatches, boundaryProbeRowIds_);
  if (buildScattered) {
    bd.hostStore->idsForGlobalRows(
        boundaryBuildIds_.data, numMatches, boundaryBuildRowIds_);
  }

  // ---- 4d. Host gather: one scattered extraction pass per output column ----
  std::vector<VectorPtr> children(outputType_->size());
  for (const auto& [outIdx, childIdx] : boundaryOutFromProbe_) {
    auto col =
        BaseVector::create(outputType_->childAt(outIdx), numMatches, pool());
    boundaryProbeStore_->gather(
        childIdx, boundaryProbeRowIds_, col, boundarySentinelScratch_);
    children[outIdx] = std::move(col);
  }
  for (const auto& [outIdx, childIdx] : boundaryOutFromBuild_) {
    auto col =
        BaseVector::create(outputType_->childAt(outIdx), numMatches, pool());
    if (buildScattered) {
      bd.hostStore->gather(
          childIdx, boundaryBuildRowIds_, col, boundarySentinelScratch_);
    } else {
      // Coalesced store: the GPU build row ids ARE the global row ids.
      bd.hostStore->gatherCoalesced(
          childIdx,
          boundaryBuildIds_.data,
          numMatches,
          col,
          boundarySentinelScratch_,
          boundaryBuildRowIds_);
    }
    children[outIdx] = std::move(col);
  }

  // This batch's host payload is no longer needed (output copied out).
  boundaryProbeStore_->clearBatches();
  rowStoreInput->clearBoundaryPayload();

  {
    auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - tpGatherStart)
                     .count();
    addRuntimeStat(
        "boundaryHostGatherNanos",
        RuntimeCounter(nanos, RuntimeCounter::Unit::kNanos));
  }

  // skip_output parity with the other arms: they run the (GPU) gather and
  // then drop the batch; boundary runs its (host) gather — the cost under
  // study — and drops the assembled batch the same way.
  if (CudfConfig::getInstance().benchmarkSkipOutput) {
    std::vector<VectorPtr> dummy(outputType_->size());
    for (int i = 0; i < outputType_->size(); i++) {
      dummy[i] =
          BaseVector::createNullConstant(outputType_->childAt(i), 1, pool());
    }
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, 1, std::move(dummy));
  }

  // CPU RowVector out. Downstream CudfToVelox passes non-CudfVector inputs
  // through untouched, so this needs no D2H conversion stage.
  return std::make_shared<RowVector>(
      pool(),
      outputType_,
      nullptr,
      static_cast<vector_size_t>(numMatches),
      std::move(children));
}


// ============================================================================
// RowHashJoinBridgeTranslator
// ============================================================================

std::unique_ptr<exec::Operator> RowHashJoinBridgeTranslator::toOperator(
    exec::DriverCtx* ctx,
    int32_t id,
    const core::PlanNodePtr& node) {
  auto joinNode = std::dynamic_pointer_cast<const core::HashJoinNode>(node);
  if (joinNode) {
    return std::make_unique<RowHashJoinProbe>(id, ctx, joinNode);
  }
  return nullptr;
}

std::unique_ptr<exec::JoinBridge>
RowHashJoinBridgeTranslator::toJoinBridge(const core::PlanNodePtr& node) {
  auto joinNode = std::dynamic_pointer_cast<const core::HashJoinNode>(node);
  // Only claim join nodes the row path implements (mirrors the adapter
  // predicate in OperatorAdapters.cpp); others fall through to the next
  // registered translator (CudfHashJoinBridgeTranslator) -- 2026-08-21.
  if (joinNode && rowJoinSupported(*joinNode)) {
    return std::make_unique<RowHashJoinBridge>();
  }
  return nullptr;
}

exec::OperatorSupplier RowHashJoinBridgeTranslator::toOperatorSupplier(
    const core::PlanNodePtr& node) {
  auto joinNode = std::dynamic_pointer_cast<const core::HashJoinNode>(node);
  if (joinNode) {
    return [joinNode](int32_t operatorId, exec::DriverCtx* ctx) {
      return std::make_unique<RowHashJoinBuild>(operatorId, ctx, joinNode);
    };
  }
  return nullptr;
}

} // namespace facebook::velox::cudf_velox
