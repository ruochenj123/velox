/*
 * RowOrderBy.h (branch row-sort, 2026-08-24)
 *
 * Row-wise GPU sort. Consumes fixed-stride row batches (RowStoreVector from
 * the row pack / row joins, possibly through a gather LocalPartition) or
 * (row pack output only), concatenates them
 * into one row store, sorts on the key fields (extracted to cudf columns,
 * cudf::sorted_order) and applies the permutation with ONE row gather --
 * the row-native counterpart of cudf::sort_by_key's per-column gathers.
 *
 * Spine deferral: with a crossing-set input (keys + __rowid + provenance)
 * only the keys and the rowid are sorted/gathered on the GPU; the payload
 * is materialized from the retained host batches by the permutation, at
 * the exit (host emission when the consumer is CudfToVelox, else uploaded
 * for a columnar consumer). Output is emitted in chunks.
 */
#pragma once

#include "velox/experimental/cudf/exec/BoundaryHostStore.h"
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/GpuFixedRowStore.h"
#include "velox/experimental/cudf/exec/RowStoreVector.h"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/Operator.h"

#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox {

class RowOrderBy : public CudfOperatorBase {
 public:
  RowOrderBy(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::OrderByNode> orderByNode);

  bool needsInput() const override {
    return !noMoreInput_;
  }
  exec::BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return exec::BlockingReason::kNotBlocked;
  }
  bool isFinished() override {
    return finished_;
  }

  const std::shared_ptr<const core::OrderByNode>& orderByNode() const {
    return orderByNode_;
  }

  /// Sort-key column names of an OrderByNode (the row pack's crossing set /
  /// null-key guard when it feeds a row sort).
  static std::vector<std::string> sortKeyNames(const core::OrderByNode& node);

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doNoMoreInput() override;
  void doClose() override;

 private:
  // Output batch size: Velox's own rule (preferred_output_batch_bytes /
  // row size, capped at max_output_batch_rows), the same sizing the
  // baseline OrderBy and CudfToVelox use -- resolved once with the layout.
  int32_t chunkRows_ = 1 << 20;

  void captureLayout(const RowStoreVector& v);
  void concatenateRowInputs();
  // 2026-10-13 (--sort_compact_survivors): survivor compaction at the input.
  void compactInput(RowStoreVector& rs);
  void startCompactWorkers(int32_t n);
  void submitCompact(std::function<void()> task);
  // Drains the queue and joins the workers; rethrows a worker error when
  // `rethrow`.
  void finishCompactWorkers(bool rethrow);
  // Light scattered store over `batches` (global rowid = concatenation
  // index) + the bucket table that maps a rowid to its batch.
  void buildScatteredStore(
      const RowTypePtr& type,
      const std::vector<RowVectorPtr>& batches,
      int64_t totalRows);
  void sortRows();
  void resolveOutputOnce();
  int32_t fieldIndexOf(const std::string& name) const;

  RowVectorPtr emitHostChunk(int64_t begin, int32_t n);
  RowVectorPtr emitColumnarChunk(int64_t begin, int32_t n);
  std::vector<std::unique_ptr<cudf::column>> transposeChunkColumns(
      const uint8_t* base,
      const uint8_t* nullBase,
      int32_t n,
      bool withRowId = false);
  // Deferred columnar chunk: transposed GPU-side columns kept between the
  // id read and the splice (transpose-first, round 6).
  std::vector<std::unique_ptr<cudf::column>> gpuColsForChunk_;
  /// Host-gather the deferred output columns for `n` sorted rows whose
  /// GLOBAL rowids are `globalIds` (concatenation order).
  static int32_t sortGatherThreads();
  std::vector<VectorPtr> gatherDeferred(
      const std::vector<int64_t>& globalIds,
      int32_t n);

  std::shared_ptr<const core::OrderByNode> orderByNode_;
  std::vector<std::string> keyNames_;
  std::vector<cudf::order> orders_;
  std::vector<cudf::null_order> nullOrders_;
  cuda::stream_ref stream_;

  // ---- inputs ----
  std::vector<std::shared_ptr<RowStoreVector>> rowInputs_;
  int64_t totalRows_ = 0;
  int64_t totalChars_ = 0;

  // ---- concatenated layout ----
  bool layoutReady_ = false;
  std::vector<FieldDesc> fields_;
  int32_t rowWidth_ = 0;
  std::vector<std::string> fieldNames_; // empty: field i == column i
  int32_t nullStride_ = 0; // input sidecar stride (0: null-free)
  int32_t nullPad_ = 0; // sidecar stride padded to 8 for the row gather
  bool hasStrings_ = false;
  int32_t rowIdField_ = -1;
  // ONE host store for the whole sort (coalesced mode): the retained pack
  // batches are re-added in GPU concatenation order, so the global row index
  // == __rowid base + local; coalesced while the device sorts, then gathered
  // with HybridContainer's coalesced-mode extraction.
  std::unique_ptr<BoundaryHostStore> sortStore_;
  // Coalesced mode (2026-09-28): the retained batches are collected here in
  // GPU concatenation order and merged column-parallel into the empty
  // sortStore_ by BoundaryHostStore::coalesceFrom on the coalesce thread
  // (no per-batch addPayload on the operator thread). sortStoreRows_ = the
  // global rowid base of the next retained store.
  std::vector<RowVectorPtr> pendingSortBatches_;
  int64_t sortStoreRows_ = 0;
  // 2026-10-12 (--sort_scattered_ratio): gather the deferred payload straight
  // from the retained batches through a light scattered store over
  // pendingSortBatches_ instead of merging them all first, when the sort's
  // input is a small fraction of the retained rows (sort after a selective
  // join).
  bool scatteredGather_ = false;
  std::unique_ptr<BoundaryHostStore> scatteredStore_;
  // Global rowid -> retained batch: scatteredFirst_[g >> kScatteredShift] is
  // the batch holding the bucket's first row; a short forward scan over
  // scatteredStarts_ finishes the lookup (a per-row binary search over the
  // starts cost ~3 s serially for 60M survivors).
  static constexpr int kScatteredShift = 12;
  std::vector<int64_t> scatteredStarts_;
  std::vector<int32_t> scatteredFirst_;
  // 2026-10-13 (--sort_compact_survivors): a Sort after a join gathers its
  // survivors' payload batch by batch as its input arrives. Each input batch's
  // __rowid field (local ids into the probe's retained store it carries) is
  // copied back, and a worker gathers those rows -- in input order, so
  // sequentially -- from the retained store into a compact chunk; the
  // retained store is released once gathered. Chunks follow the input order,
  // so a survivor's compact id == its position in the concatenated rows
  // (rewritten into __rowid after the concatenation), and the final gather
  // reads the chunks through the scattered path. Replaces the merge of ALL
  // retained probe rows that starts only after the last input.
  bool compactSurvivors_ = false;
  RowTypePtr compactProvType_; // the probe stores' full row type
  RowTypePtr compactType_; // output columns the probe stores hold
  std::vector<int32_t> compactStoreCols_; // their child index in the store
  std::vector<std::shared_ptr<RowVectorPtr>> compactChunks_;
  rmm::device_buffer compactIotaDev_;
  int32_t compactIotaCap_ = 0;
  int64_t compactIdsNanos_ = 0;
  int64_t compactWaitNanos_ = 0;
  std::atomic<int64_t> compactGatherNanos_{0};
  std::vector<std::thread> compactWorkers_;
  std::deque<std::function<void()>> compactQueue_;
  std::mutex compactMutex_;
  std::condition_variable compactCv_;
  bool compactStop_ = false;
  std::exception_ptr compactError_;
  std::vector<const char*> rowsScratch_;
  std::vector<exec::HybridRowId> idsScratch_;
  // Parallel deferred gather: per-thread scratch (see gatherDeferred).
  std::vector<std::vector<const char*>> rowsScratchT_;
  std::vector<std::vector<exec::HybridRowId>> idsScratchT_;
  // Deferred + CPU exit: only the sorted __rowid column is kept on the device.
  bool idsOnly_ = false;
  // CPU exit after a join (2026-09-10): deferred columns come from the
  // probe's retained store, the rest (eager build side) from the sorted rows.
  bool mixedExit_ = false;
  rmm::device_buffer sortedIds_;
  rmm::device_buffer fieldsBuffer_; // FieldDesc[] on device

  // ---- sorted data ----
  rmm::device_buffer sorted_;
  rmm::device_buffer sortedNulls_;
  rmm::device_buffer heap_; // string bytes (shared by all rows)

  // ---- output ----
  int emitHost_ = -1;
  std::vector<int32_t> outFieldIdx_; // per output column, -1 = deferred
  std::vector<int32_t> deferredCols_;
  int64_t cursor_ = 0;
  bool finished_ = false;
  std::vector<uint8_t> hostRows_; // prefetch target (next chunk)
  std::vector<uint8_t> hostRowsCur_; // chunk being extracted
  int64_t prefetchBegin_ = -1;
  std::vector<uint8_t> hostNulls_;
  std::vector<uint8_t> hostChars_;
  // Mixed host exit (2026-09-28): pinned double buffer for the chunk rows, so
  // the next chunk's D2H really overlaps this chunk's extraction (a D2H into
  // pageable memory blocks the host), and the heap D2H runs in the
  // background during the sort-store merge.
  uint8_t* pinnedRows_[2] = {nullptr, nullptr};
  int32_t pinnedCur_ = 0;
  bool hostExtractPath() const;
  std::shared_ptr<const std::vector<uint8_t>> hostCharsShared_; // native output
  bool hostCharsReady_ = false;
  rmm::device_buffer idsDev_;
  rmm::device_buffer strOffsetsDev_; // int64[n+1] scratch
  std::vector<exec::HybridRowId> rowIdsScratch_;
  std::vector<const char*> sentinelScratch_;
};

/// True when `next` is a gather CudfLocalPartition whose plan parent is an
/// OrderByNode that will run as RowOrderBy: rows may be emitted to it.
bool rowSortConsumesGather(
    const exec::Operator* next,
    const core::PlanNodePtr& planRoot);

} // namespace facebook::velox::cudf_velox
