/*
 * RowHashJoin.h
 *
 * Row-wise hash join operators for Velox cudf integration.
 *
 * These operators implement the same join semantics as CudfHashJoin but
 * use a fixed-stride row store for materialization (gather) instead of
 * columnar cudf::gather(). This enables comparing row-wise vs column-wise
 * gather performance within the Velox execution framework.
 *
 * Pipeline:
 *   CPU TableScan → Filter → Project → [CudfFromVelox] →
 *     RowHashJoinBuild (GPU: col→row transpose, extract keys, build HT)
 *     RowHashJoinProbe (GPU: col→row transpose, extract keys, probe, row gather)
 *
 * Restrictions (benchmark-only):
 *   - Join types: INNER, LEFT SEMI (filter), ANTI, RIGHT SEMI (filter) and
 *     RIGHT OUTER; the non-inner types need the row-native hash table
 *     (--row_table) and can be switched off with --row_join_types=false.
 *     See rowJoinSupported().
 *   - No filter expressions (no residual / non-equi join predicates)
 *   - Fixed-width join keys, never NULL (the row pack and the transposes
 *     reject NULL keys); composite (multi-column) keys supported
 *
 * Non-inner join types (2026-12-22) reuse the row layout, the hash table,
 * the chain walk and the row gather; they differ in what a match produces
 * and in which side's rows are emitted:
 *
 *   type         matcher output                 emitted rows
 *   ----------   ----------------------------   ---------------------------
 *   INNER        (probe id, build id) pairs     probe + build fields
 *   LEFT SEMI    probe ids with >= 1 match      probe fields
 *   ANTI         probe ids with no match        probe fields
 *   RIGHT SEMI   one byte per build row         build fields of marked rows,
 *                                               after the last probe batch
 *   RIGHT OUTER  pairs + byte per build row     pairs per batch; unmarked
 *                                               build rows with NULL probe
 *                                               fields after the last batch
 */

#pragma once

#include "velox/experimental/cudf/exec/CudfHashJoin.h" // CudfHashJoinBridge
#include "velox/experimental/cudf/exec/CudfOperator.h"
#include "velox/experimental/cudf/exec/GpuFixedRowStore.h"
#include "velox/experimental/cudf/exec/HostRowVector.h"
#include "velox/experimental/cudf/exec/GpuRowHashTable.cuh"
#include "velox/experimental/cudf/exec/GpuRowOps.cuh"
#include "velox/experimental/cudf/vector/CudfVector.h"

#include "velox/core/PlanNode.h"
#include "velox/exec/JoinBridge.h"
#include "velox/exec/Operator.h"

#include "velox/experimental/cudf/exec/BoundaryHostStore.h"

#include <cudf/join/hash_join.hpp>
#include <cudf/table/table.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace facebook::velox::cudf_velox {

class RowStoreVector; // RowStoreVector.h (included by the .cpp)

/// True iff the row-native join implements `node`: no filter, and INNER, or
/// (with the row-native hash table and --row_join_types) LEFT SEMI FILTER,
/// ANTI, RIGHT SEMI FILTER or RIGHT. The single predicate behind the
/// build/probe adapters and the bridge translator, which must agree.
bool rowJoinSupported(const core::HashJoinNode& node);

/// Join types whose OUTPUT rows come from the build side (RIGHT SEMI,
/// RIGHT OUTER): the probe's rows do not flow through such a join.
inline bool rowJoinEmitsBuildRows(core::JoinType t) {
  return t == core::JoinType::kRight || t == core::JoinType::kRightSemiFilter;
}

// ============================================================================
// Bridge: extends CudfHashJoinBridge to also carry row-store data
// ============================================================================

class RowHashJoinBridge : public exec::JoinBridge {
 public:
  struct BuildData {
    // Row store on GPU (entire build table in row layout)
    GpuFixedRowStore gpuRowStore{};
    // Ownership of device memory
    rmm::device_buffer rowBuffer;
    rmm::device_buffer fieldsBuffer;
    // Hash join object built from key column(s)
    std::shared_ptr<cudf::hash_join> hashJoin;
    // Key columns on GPU (one buffer per join key, extracted from row store).
    // cudf::hash_join references the build key table for its lifetime, so these
    // buffers must outlive `hashJoin`.
    std::vector<rmm::device_buffer> keyBuffers;
    int64_t numRows;
    int32_t rowWidth;
    // Host-side field descriptors (for probe to compute output layout)
    std::vector<FieldDesc> hostFields;
    // Subset-pack (pruned) builds: field names, for BY-NAME resolution.
    std::vector<std::string> hostFieldNames;

    // ---- Boundary-hybrid (CudfConfig::benchmarkBoundaryHybrid) ----
    // When set, the GPU row store above holds ONLY the join-key columns
    // (keys-only layout, join-key order: field k == rightKeys[k]) and the
    // build PAYLOAD never left the host: it lives in `hostStore`, batches
    // added in the exact GPU-concatenation order, so the build row ids
    // produced by `hashJoin` (global over the concatenated build) map to
    // (batchId, rowInBatch) via hostStore->idForGlobalRow(). The probe
    // gathers build payload host-side for survivors only.
    bool boundaryHybrid{false};
    std::shared_ptr<BoundaryHostStore> hostStore;
    // v2 build-side deferral (2026-09-03, --boundary_build_defer): the
    // build's per-batch provenance stores were merged into `hostStore` in
    // GPU-concat order (global row id == build row id); the GPU rows hold
    // the pruned crossing set only, and the probe materializes the build's
    // deferred output columns from `hostStore` for survivors.
    bool buildDeferred{false};
    // Layout of hostStore for the probe's gather: scattered (batch,row) ids
    // (true; also the per-driver-coalesced store, which holds one merged
    // batch per build driver) or one globally-indexed coalesced batch.
    bool hostStoreScattered{true};
    // Per-driver coalesced chunks under one container group (the CPU
    // build-side layout); when set, the probe gathers build payload here.
    // 2026-09-27: lazy (coalesce waited for at the first probe gather).
    std::shared_ptr<LazyMultiBoundaryHostStore> hostMultiStore;
    // Build rows' __rowid field was rewritten to (driver << 48 | local) at
    // build time; the probe gathers that field for survivors and hands the
    // container-encoded ids straight to the extraction (CPU parity).
    bool buildIdsEncoded{false};
    int32_t rowIdFieldOffset{-1};
    // Field index of that __rowid in the build row (for the output gather's
    // null-sidecar mapping; the field itself is never null).
    int32_t rowIdFieldIndex{-1};

    // ---- Row-native N:M matcher (CudfConfig::benchmarkRowTable) ----
    // Chained multimap built directly over the key rows of gpuRowStore
    // (keys-only store under boundary-hybrid; full row store otherwise —
    // either way the keys are read row-native, never extracted to columns).
    // When set, hashJoin/keyBuffers above are NOT built and the probe runs
    // the two-pass count+refill probe from GpuRowHashTable.cuh instead of
    // cudf::hash_join::inner_join.
    bool hasRowTable{false};
    RowNativeHashTable rowTable{}; // device ptrs into the buffers below
    rmm::device_buffer rowTableHeads; // [capacity] int32
    rmm::device_buffer rowTableNextFp; // [numRows] uint64
    // [numRows] uint64 stored packed keys; non-empty iff rowTable.pack is
    // enabled without exactFp (composite-key range packing, 2026-08-19).
    rmm::device_buffer rowTablePackedKeys;

    // ---- Null sidecar (2026-08-17 null support; appended for ABI) ----
    // Concatenated per-row null bytes for the build store (bit set = NULL).
    // Present (nullStride > 0) iff any input RowStoreVector carried one;
    // batches without a sidecar contribute zeroed (all-valid) bytes.
    rmm::device_buffer nullBuffer;
    int32_t nullStride{0};
    // Out-of-line string heap of the build rows; gpuRowStore.chars points
    // into it.
    rmm::device_buffer charsBuffer;

    // ---- RIGHT SEMI / RIGHT OUTER (2026-12-22) ----
    // One byte per build row, zeroed at build time and set to 1 by the
    // probe drivers for every build row that found a match. Shared by all
    // probe drivers (each writes on its own stream; racing writers store
    // the same value). Read once, by the last probe driver, after every
    // driver has drained its stream. Empty for the other join types.
    rmm::device_buffer buildMatched;
  };

  void setBuildData(std::shared_ptr<BuildData> data);
  std::shared_ptr<BuildData> dataOrFuture(ContinueFuture* future);

  void setBuildStream(cuda::stream_ref stream);
  std::optional<cuda::stream_ref> getBuildStream();

 private:
  std::shared_ptr<BuildData> buildData_;
  std::optional<cuda::stream_ref> buildStream_;
};

// ============================================================================
// Build operator: col→row transpose + extract keys + build hash table
// ============================================================================

class RowHashJoinBuild : public CudfOperatorBase {
 public:
  RowHashJoinBuild(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::HashJoinNode> joinNode);

  bool needsInput() const override;
  exec::BlockingReason isBlocked(ContinueFuture* future) override;
  bool isFinished() override;

  /// Boundary-hybrid: CudfFromVelox asks the downstream join operator which
  /// columns are join keys so it can pack ONLY those across the boundary.
  const std::shared_ptr<const core::HashJoinNode>& joinNode() const {
    return joinNode_;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doNoMoreInput() override;

 private:
  std::shared_ptr<const core::HashJoinNode> joinNode_;
  std::vector<RowVectorPtr> inputs_;  // RowStoreVector or CudfVector
  // Per-driver overlapped coalesce of the build's deferred payload
  // (--boundary_build_defer; coalesced build stores): each
  // driver merges ITS retained batches on a background thread while the
  // other drivers are still ingesting; the finalizer links the per-driver
  // merged batches (own first, then peers in collection order == the GPU
  // concat order). Same overlap as the CPU HashBuild's hybrid coalesce.
  std::shared_ptr<BoundaryHostStore> driverProvStore_;
  // 2026-09-27: per-driver coalesce as an async task holding only the store
  // (not `this`); its future goes to the probe's LazyMultiBoundaryHostStore.
  std::shared_future<int64_t> coalesceDone_;
  // Rows retained by this driver (the store itself is filled by the
  // background merge, so its row count is not readable until then).
  int64_t driverProvRows_ = 0;
  ContinueFuture future_{ContinueFuture::makeEmpty()};
};

// ============================================================================
// Probe operator: col→row transpose + extract keys + probe + row gather
// ============================================================================

class RowHashJoinProbe : public CudfOperatorBase {
 public:
  RowHashJoinProbe(
      int32_t operatorId,
      exec::DriverCtx* driverCtx,
      std::shared_ptr<const core::HashJoinNode> joinNode);

  bool needsInput() const override;
  exec::BlockingReason isBlocked(ContinueFuture* future) override;
  bool isFinished() override;

  /// Boundary-hybrid: CudfFromVelox asks the downstream join operator which
  /// columns are join keys so it can pack ONLY those across the boundary.
  const std::shared_ptr<const core::HashJoinNode>& joinNode() const {
    return joinNode_;
  }

 protected:
  void doAddInput(RowVectorPtr input) override;
  RowVectorPtr doGetOutput() override;
  void doNoMoreInput() override;

 private:
  // ---- Boundary-hybrid (CudfConfig::benchmarkBoundaryHybrid) ----

  // Grow-on-demand pinned host staging for the survivor-id readback (the D2H
  // of the two int32 id arrays). Pinned so the copy is a true async DMA
  // followed by one stream sync, not a pageable staging crawl.
  struct PinnedIdBuffer {
    int32_t* data = nullptr;
    int64_t capacity = 0; // elements
    void ensure(int64_t n);
    ~PinnedIdBuffer();
  };
  // Reused pinned (page-locked) host bytes for the CPU exit's row chunks:
  // fixed size after the first ensure() (one crossing block, --pack_block_mb).
  // Pinned host buffer backed by a PROCESS-LIFETIME pool (2026-10-05):
  // cudaHostAlloc/cudaFreeHost serialize the CUDA driver and cost ms per
  // 100 MB, so per-operator buffers made every query (and every driver) pay
  // that again -- measured as the whole gain of the pinned deferred upload
  // vanishing on queries with one batch per driver. ensure() acquires a
  // pooled buffer on first use (best fit by capacity, grown by doubling);
  // the destructor returns it to the pool with its memory intact.
  struct PinnedBytes {
    uint8_t* data = nullptr;
    size_t capacity = 0; // bytes
    void* slot = nullptr; // pool entry (PinnedPoolBuffer)
    void ensure(size_t bytes);
    ~PinnedBytes();
  };

  // The entire boundary-hybrid probe path: extract keys from the keys-only
  // row store, GPU probe, read back survivor (probe-local, build-global) id
  // pairs, gather payload host-side from the retained batches, emit a CPU
  // RowVector. Returns the output vector (or nullptr for zero matches).
  RowVectorPtr boundaryProbe(
      const std::shared_ptr<RowStoreVector>& rowStoreInput,
      cuda::stream_ref stream);

  // Per-batch host retention of the CURRENT probe batch's payload (cleared
  // after each batch; probe survivor ids are batch-local).
  std::unique_ptr<BoundaryHostStore> boundaryProbeStore_;
  PinnedIdBuffer boundaryProbeIds_; // survivors: probe row within batch
  PinnedIdBuffer boundaryBuildIds_; // survivors: global build row id
  // Output column -> source mapping (computed once): (output idx, child idx
  // in the probe/build input row type).
  bool boundaryLayoutReady_ = false;
  std::vector<std::pair<int32_t, int32_t>> boundaryOutFromProbe_;
  std::vector<std::pair<int32_t, int32_t>> boundaryOutFromBuild_;
  // Reused scratch: scattered ids for the two gathers, plus the non-null
  // sentinel `rows` array HybridContainer's extraction API requires
  // (per-driver so the SHARED build-side store stays immutable in gather).
  std::vector<exec::HybridRowId> boundaryProbeRowIds_;
  std::vector<exec::HybridRowId> boundaryBuildRowIds_;
  std::vector<const char*> boundarySentinelScratch_;

  std::shared_ptr<const core::HashJoinNode> joinNode_;
  ContinueFuture future_{ContinueFuture::makeEmpty()};

  // Build-side data from bridge
  std::shared_ptr<RowHashJoinBridge::BuildData> buildData_;
  std::optional<cuda::stream_ref> buildStream_;

  // Per-probe-batch state
  RowVectorPtr input_;

  // Row layout metadata (computed once from output type)
  std::vector<FieldDesc> probeFields_;
  int32_t probeRowWidth_ = 0;
  std::vector<FieldDesc> outputFields_;
  int32_t outputRowWidth_ = 0;

  // Column index mappings
  std::vector<cudf::size_type> leftKeyIndices_;
  std::vector<cudf::size_type> leftColumnIndicesToGather_;
  std::vector<int> leftColumnOutputIndices_;
  std::vector<cudf::size_type> rightColumnIndicesToGather_;
  std::vector<int> rightColumnOutputIndices_;

  // Selective gather: field mappings (src_offset -> dst_offset) for output
  std::vector<FieldMapping> probeGatherMappings_;
  std::vector<FieldMapping> buildGatherMappings_;
  rmm::device_buffer probeGatherMappingsBuffer_;  // FieldMapping[] on GPU
  rmm::device_buffer buildGatherMappingsBuffer_;  // FieldMapping[] on GPU
  rmm::device_buffer outputFieldsBuffer_;          // FieldDesc[] on GPU for output
  bool outputLayoutComputed_ = false;

  // ---- Null sidecar plumbing (2026-08-17; appended for ABI) ----
  // Per-mapping source/destination FIELD indices (device int32 arrays,
  // parallel to the FieldMapping buffers) so the gather can copy sidecar
  // bits, which are addressed by field index rather than byte offset.
  rmm::device_buffer probeGatherSrcFieldBuffer_;
  rmm::device_buffer probeGatherDstFieldBuffer_;
  rmm::device_buffer buildGatherSrcFieldBuffer_;
  rmm::device_buffer buildGatherDstFieldBuffer_;
  // Output null sidecar for the current batch (rows = numMatches) and the
  // output stride; allocated only when an input store carries nulls.
  rmm::device_buffer outputNullBuffer_;
  // ---- Spine deferral v2 (2026-08-24) ----
  // Crossing-set field names of the probe input ("" entries never resolve);
  // per-batch provenance store + the hidden __rowid field indices.
  std::vector<std::string> probeFieldNames_;
  std::shared_ptr<BoundaryHostStore> probeProvStore_;
  int32_t probeRowIdField_ = -1;
  int32_t outputRowIdField_ = -1;
  // Build-side deferral at a CPU exit (2026-09-30): the build rowRef
  // (driver << 48 | local) rides in the output row as one more trailing field
  // and returns with the rows; -1 when the build side is not deferred.
  int32_t outputBuildRowIdField_ = -1;
  std::vector<uint64_t> buildRowRefsHost_; // per output row, read per chunk
  std::vector<int32_t> deferredOutputCols_; // outType indices materialized late
  std::vector<int32_t> deferredBuildOutputCols_; // build cols from bd.hostStore
  std::vector<int32_t> materializeIds_;
  std::vector<exec::HybridRowId> materializeRowIds_;
  std::vector<const char*> materializeSentinelScratch_;
  bool hostExit_ = false; // consumer is CudfToVelox: emit host RowVector
  std::vector<uint8_t> hostRowsScratch_;
  PinnedBytes hostRowsPinned_; // CPU-exit row chunk (host extraction)
  PinnedBytes hostRowsPinned2_; // second chunk buffer (double buffering)
  std::vector<uint8_t> hostCharsScratch_;
  std::vector<uint8_t> hostNullsScratch_;
  RowVectorPtr makeHostOutput(
      int32_t numMatches,
      cuda::stream_ref stream,
      const int32_t* buildIdsDev = nullptr);
  void d2hHeapAndNulls(int32_t numMatches, cuda::stream_ref stream);
  void d2hExtractRows(
      int32_t numMatches,
      cuda::stream_ref stream,
      HostRowExtractor& ex,
      const std::function<void(int64_t, int64_t, const uint8_t*)>& onChunk);
  std::vector<std::unique_ptr<cudf::column>> transposeGpuOutputColumns(
      int32_t numMatches,
      cuda::stream_ref stream,
      bool withRowId = false);
  bool nextIsBuild_ = false; // our output is a later join's BUILD side
  // 2026-10-05 (--build_feed_rows): deferral-capable join feeding a BUILD
  // emits rows in ONE layout for eager and deferred batches: every output
  // column has a slot (deferred ones are filled after the host gather +
  // upload) plus a trailing 8 B field (the probe __rowid, or padding when
  // the batch is eager).
  bool matRows_ = false;
  PinnedBytes matIdsPinned_;          // survivors' row ids, D2H
  rmm::device_buffer matIdsDev_;      // the __rowid field as a column
  // Uploaded deferred columns of the previous batch, kept until the next
  // batch so the fill kernels never outlive their sources.
  std::vector<std::unique_ptr<cudf::column>> matUploadedCols_;
  /// Host gather of the deferred probe columns for the survivors `ids64`
  /// (probe __rowid per output row) + upload; columns in
  /// deferredOutputCols_ order.
  std::vector<std::unique_ptr<cudf::column>> gatherUploadDeferred(
      const int64_t* ids64,
      int32_t numMatches,
      cuda::stream_ref stream);
  // 2026-10-05 (--deferred_pinned_upload): the deferred columns gathered
  // straight into pinned staging and uploaded asynchronously. Fixed-width
  // columns arrive as a device buffer of values; strings as a device buffer
  // of int32 offsets plus their chars still in pinned memory (the caller
  // DMAs them where it wants them: a strings column, or the batch heap).
  struct DeferredUploadCol {
    bool isString = false;
    rmm::device_buffer data;     // fixed: numMatches * width
    rmm::device_buffer offsets;  // string: (numMatches + 1) * int32
    const uint8_t* charsHost = nullptr; // string: pinned staging
    int64_t charsBytes = 0;
  };
  /// Returns false (nothing uploaded) when the batch cannot take the pinned
  /// path: NULLs, non-light / non-flat retained columns, or the flag off.
  bool gatherUploadDeferredPinned(
      const int64_t* ids64,
      int32_t numMatches,
      cuda::stream_ref stream,
      std::vector<DeferredUploadCol>& out);
  PinnedBytes matStageValues_;  // fixed values + string offsets
  PinnedBytes matStageChars_;   // string bodies
  std::vector<StringView> matViews_;
  std::vector<DeferredUploadCol> matUpload_; // previous batch's (see above)
  /// Reads the survivors' ids back, gathers + uploads the deferred columns
  /// and writes them into their slots of the gathered output rows
  /// (probeGatherBuffer_); string bytes are appended to outputCharsBuffer_.
  void fillDeferredIntoRows(int32_t numMatches, cuda::stream_ref stream);

  // ---- Out-of-line strings (eager compaction) ----
  rmm::device_buffer probeCharsBuffer_;   // heap of a transposed CudfVector probe
  std::vector<StringGatherField> outputStringFields_; // string fields in output
  rmm::device_buffer outputStringFieldsBuffer_;       // device copy
  rmm::device_buffer outputStrOffsetsBuffer_;         // int32 slot offsets
  rmm::device_buffer outputRowBaseBuffer_;            // int64[numMatches+1]
  rmm::device_buffer outputCharsBuffer_;              // compacted heap
  int32_t outputNullStride_ = 0;

  // Pre-allocated device buffers (reused per batch)
  rmm::device_buffer probeRowBuffer_;      // probe rows on GPU
  rmm::device_buffer probeFieldsBuffer_;   // FieldDesc on GPU
  std::vector<rmm::device_buffer> probeKeyBuffers_;  // extracted probe keys (one per join key)
  rmm::device_buffer probeGatherBuffer_;   // gathered output rows

  int64_t probeRowCapacity_ = 0;
  int64_t probeKeyCapacity_ = 0;
  int64_t gatherCapacity_ = 0;
  bool fieldsUploaded_ = false;

  // ---- Row-native matcher scratch (CudfConfig::benchmarkRowTable) ----
  // Reused across batches: per-probe-row match counts, scanned offsets, cub
  // scan temp storage, and the device total. Grown on demand.
  rmm::device_buffer rowTableCounts_; // [probeRows] int32
  rmm::device_buffer rowTableOffsets_; // [probeRows] int32
  rmm::device_buffer rowTableScanTemp_; // cub temp
  rmm::device_buffer rowTableTotal_; // 1 int32
  int64_t rowTableProbeCapacity_ = 0;
  size_t rowTableScanTempBytes_ = 0;

  // Runs the MATCHER over one probe batch — the shared front half of the
  // regular and boundary-hybrid probe paths. keyDescs[k] locates join key k
  // inside probeStore's rows (full-layout offsets for the regular path,
  // keys-only offsets for boundary). Dispatches to the row-native table
  // (bd.hasRowTable) or extract-keys + cudf::hash_join, emits
  // matcherWallNanos/matcherMatches when enabled, fills the id vectors and
  // returns the match count.
  int32_t runMatcher(
      const GpuFixedRowStore& probeStore,
      const std::vector<FieldDesc>& keyDescs,
      int32_t probeRows,
      cuda::stream_ref stream,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>& rightIndices);

  // Runs the row-native two-pass probe (count + scan + refill) for the
  // current batch: returns numMatches and fills left/right id vectors
  // (probe-local, build-global row ids — same contract as
  // cudf::hash_join::inner_join). Syncs `stream` once to read the total.
  int32_t rowTableProbe(
      const GpuFixedRowStore& probeStore,
      const RowKeyLayout& probeKeys,
      int32_t probeRows,
      cuda::stream_ref stream,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>& rightIndices);

  // ---- Non-inner join types (2026-12-22) ----
  core::JoinType joinType_{core::JoinType::kInner};
  // LEFT SEMI / ANTI: the output holds probe fields only.
  bool probeOnlyOutput_ = false;
  // RIGHT SEMI / RIGHT OUTER: matches are recorded per build row
  // (BuildData::buildMatched) and build rows are emitted after the last
  // probe batch by the last probe driver to arrive.
  bool trackBuildMatches_ = false;
  bool lastProbeDriver_ = false; // this driver runs the end-of-probe pass
  bool finalPrepared_ = false;
  bool finalDone_ = false;
  // Build row ids of the end-of-probe pass and the emit cursor.
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> finalBuildIds_;
  int64_t finalRows_ = 0;
  int64_t finalPos_ = 0;
  // RIGHT OUTER: sidecar bit pattern marking the probe-side output fields
  // NULL (ORed into every unmatched build row).
  rmm::device_buffer rightNullPattern_;
  // Stream of this driver's last probe batch; drained before the driver
  // reports to the end-of-probe barrier.
  std::optional<cuda::stream_ref> lastStream_;

  // LEFT SEMI / ANTI matcher: fills leftIndices with the ids of the probe
  // rows that have (semi) / lack (anti) a match; returns their number.
  int32_t rowTableProbeExistence(
      const GpuFixedRowStore& probeStore,
      const RowKeyLayout& probeKeys,
      int32_t probeRows,
      bool emitOnMatch,
      cuda::stream_ref stream,
      std::unique_ptr<rmm::device_uvector<cudf::size_type>>& leftIndices);
  // Grows the count / offset / scan scratch of the row-table probe to n rows.
  void ensureRowTableScratch(int32_t n, cuda::stream_ref stream);
  // End-of-probe pass: compacts BuildData::buildMatched into finalBuildIds_
  // (matched rows for RIGHT SEMI, unmatched rows for RIGHT OUTER).
  void prepareFinalBuildRows(cuda::stream_ref stream);

  bool initialized_ = false;
  bool finished_ = false;

  // Terminal detection: whether this probe is the LAST row-mode join in the
  // chain (its downstream consumer is a columnar cudf operator, not another
  // RowHashJoinProbe). When terminal, doGetOutput emits a column-major
  // CudfVector (row->col transpose) instead of a row-major RowStoreVector.
  // Tri-state: -1 = not yet determined, 0 = chained (emit RowStoreVector),
  // 1 = terminal (emit CudfVector).
  int emitColumnar_ = -1;

  // Build a column-major CudfVector from the gathered row buffer.
  RowVectorPtr makeColumnarOutput(
      int32_t numMatches,
      cuda::stream_ref stream);
};


// ============================================================================
// Bridge translator: connects plan node to row-wise operators
// ============================================================================

class RowHashJoinBridgeTranslator : public exec::Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<exec::Operator> toOperator(
      exec::DriverCtx* ctx,
      int32_t id,
      const core::PlanNodePtr& node) override;

  std::unique_ptr<exec::JoinBridge> toJoinBridge(
      const core::PlanNodePtr& node) override;

  exec::OperatorSupplier toOperatorSupplier(
      const core::PlanNodePtr& node) override;
};

} // namespace facebook::velox::cudf_velox
