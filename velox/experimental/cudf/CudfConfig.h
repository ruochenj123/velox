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

#include <cudf/types.hpp>

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace facebook::velox::cudf_velox {

struct CudfConfig {
  /// Keys used by the initialize() method.
  static constexpr const char* kCudfEnabled{"cudf.enabled"};
  static constexpr const char* kCudfDebugEnabled{"cudf.debug_enabled"};
  static constexpr const char* kCudfMemoryResource{"cudf.memory_resource"};
  static constexpr const char* kCudfMemoryPercent{"cudf.memory_percent"};
  static constexpr const char* kCudfFunctionNamePrefix{
      "cudf.function_name_prefix"};
  static constexpr const char* kCudfAstExpressionEnabled{
      "cudf.ast_expression_enabled"};
  static constexpr const char* kCudfAstExpressionPriority{
      "cudf.ast_expression_priority"};
  static constexpr const char* kCudfJitExpressionEnabled{
      "cudf.jit_expression_enabled"};
  static constexpr const char* kCudfJitExpressionPriority{
      "cudf.jit_expression_priority"};
  static constexpr const char* kCudfOutputMr{"cudf.output_mr"};
  static constexpr const char* kCudfAllowCpuFallback{"cudf.allow_cpu_fallback"};
  static constexpr const char* kCudfLogFallback{"cudf.log_fallback"};
  static constexpr const char* kCudfBatchSizeMinThreshold{
      "cudf.batch_size_min_threshold"};
  static constexpr const char* kCudfBatchSizeMinBytes{
      "cudf.batch_size_min_bytes"};
  static constexpr const char* kCudfBatchSizeMaxThreshold{
      "cudf.batch_size_max_threshold"};
  static constexpr const char* kCudfConcatOptimizationEnabled{
      "cudf.concat_optimization_enabled"};
  static constexpr const char* kCudfStreamingGroupbyEnabled{
      "cudf.streaming_groupby_enabled"};
  static constexpr const char* kCudfStreamingGroupbyCapacityMultiplier{
      "cudf.streaming_groupby_capacity_multiplier"};
  static constexpr const char* kCudfTimestampUnit{"cudf.timestamp_unit"};
  static constexpr const char* kUcxExchange{"cudf.exchange"};
  static constexpr const char* kUcxxErrorHandling{"ucxx.error_handling"};
  static constexpr const char* kUcxIntraNodeExchange{
      "cudf.intra_node_exchange"};
  static constexpr const char* kUcxxBlockingProgress{"ucxx.blocking_progress"};
  static constexpr const char* kUcxExchangeLogLevel{"cudf.exchange_log_level"};
  static constexpr const char* kUcxPartitionedOutputBatchRows{
      "cudf.partitioned_output_batch_rows"};
  /// Query session configs for the cuDF Operators.
  static constexpr const char* kCudfTopNBatchSize{"cudf.topk_batch_size"};

  /// Singleton CudfConfig instance.
  /// Clients must set the configs below before invoking registerCudf().
  static CudfConfig& getInstance();

  /// Initialize from a map with the above keys.
  void initialize(std::unordered_map<std::string, std::string>&&);

  /// Enable cuDF by default. A query overrides it with the kCudfEnabled key,
  /// which it has to set in both the QueryConfig and the connector session
  /// properties of every catalog it reads; see 'cudf.enabled' in
  /// docs/configs.rst for why, and for what setting only one of them does.
  bool enabled{true};

  /// Enable debug printing.
  bool debugEnabled{false};

  /// Allow fallback to CPU operators if GPU operator replacement fails. Applies
  /// only to a query with cuDF enabled; one that turned it off runs on the CPU.
  bool allowCpuFallback{true};

  /// Enable GPU exchange operators (UcxExchange / UcxPartitionedOutput). This
  /// is a capability, not a request: it is read once at registerCudf() to
  /// decide whether the UCX transports are registered in this process at all.
  /// Which transport a given edge uses is named per node in the plan, so
  /// different edges of one plan may differ. Naming a transport nothing
  /// registered -- kUcx while this is false, or on a worker built without the
  /// UCX exchange -- is a user error from exec::Task, never a silent fallback.
  bool exchange{false};

  /// Whether to enable error handling in UCXX endpoints.
  bool ucxxErrorHandling{true};

  /// Whether intra-node exchange optimization is enabled.
  bool intraNodeExchange{false};

  /// Whether the UCX worker is set up for UCXX blocking progress mode: the
  /// wakeup feature on the context plus an epoll file descriptor on the worker,
  /// which is also what lets enqueueing work signal it. False creates a
  /// tag/active-message-only worker that the progress loop polls.
  ///
  /// Requesting a feature the fabric cannot provide removes that transport from
  /// UCX's selection instead of failing, so setting this on a fabric without
  /// wakeup support silently costs RDMA. Tested with this and
  /// kUcxxErrorHandling both true on InfiniBand / A100, and both false on AWS
  /// SRD, which supports neither and otherwise stops using RDMA.
  bool ucxxBlockingProgress{true};

  /// VLOG level for ucx-exchange source files.
  int32_t exchangeLogLevel{0};

  /// Minimum number of rows to accumulate in UCX partitioned output before
  /// flushing. Small inputs are buffered and concatenated when this threshold
  /// is reached, avoiding pathologically small exchange chunks. Set to 0 to
  /// disable accumulation.
  int64_t partitionedOutputBatchRows{10'000};

  /// Memory resource for cuDF.
  /// Possible values are (cuda, pool, async, arena, managed, managed_pool).
  std::string memoryResource{"async"};

  /// The initial percent of GPU memory to allocate for pool or arena memory
  /// resources.
  int32_t memoryPercent{50};

  /// Memory resource for output vectors. When set to a value different from
  /// memoryResource, a separate MR is created for output allocations.
  /// When empty, the main memoryResource is used.
  std::string outputMemoryResource;

  /// Register all the functions with the functionNamePrefix.
  std::string functionNamePrefix;

  /// Enable AST in expression evaluation.
  bool astExpressionEnabled{true};

  /// Enable JIT in expression evaluation.
  bool jitExpressionEnabled{true};

  /// Priority of AST expression. Expression with higher priority is chosen for
  /// a given root expression.
  /// Example:
  /// Priority of expression that uses individual cuDF functions is 50.
  /// If AST priority is 100 then for a velox expression node that is supported
  /// by both, AST will be chosen as replacement for cudf execution, if AST
  /// priority is 25 then standalone cudf function is chosen.
  int astExpressionPriority{100};

  /// Priority of JIT expression.
  int jitExpressionPriority{101};

  /// Whether to log a reason for falling back to Velox CPU execution.
  bool logFallback{true};

  /// Whether to insert CudfBatchConcat operators before supported Cudf
  /// operators.
  /// This can improve performance by reducing the number of cuda kernel
  /// launches on addInput of certain operators. Inputs are collected until
  /// batchSizeMinBytes is reached, or batchSizeMinThreshold otherwise.
  /// batchSizeMaxThreshold limits the rows in a concatenated batch.
  bool concatOptimizationEnabled{false};

  /// Use libcudf's persistent streaming_groupby for eligible final grouped
  /// aggregations. This is opt-in while it supports only a subset of the
  /// aggregation combinations supported by the regular cuDF groupby path.
  bool streamingGroupbyEnabled{false};

  /// Multiplier used to derive streaming_groupby's initial logical capacity
  /// from the first batch and to grow capacity when it is exhausted.
  double streamingGroupbyCapacityMultiplier{2.0};

  /// Minimum rows to accumulate before GPU-side concatenation (default 100k).
  /// Applies when batchSizeMinBytes is unset, and always to zero-column
  /// vectors, which have no GPU buffers to measure.
  int32_t batchSizeMinThreshold{100000};

  /// Estimated GPU bytes (CudfVector::estimateFlatSize()) to accumulate before
  /// concatenation. Overrides batchSizeMinThreshold when set.
  ///
  /// This is a flush threshold, not a bound: inputs are buffered whole, so the
  /// buffer can exceed it by up to one input. Peak GPU usage is about twice the
  /// buffered bytes while cudf::concatenate builds the output, plus any
  /// batchSizeMaxThreshold splits not yet drained downstream.
  ///
  /// With string columns, keep this well under 2 GiB unless
  /// LIBCUDF_LARGE_STRINGS_ENABLED is set; cuDF rejects strings columns whose
  /// character data overflows 32-bit offsets.
  std::optional<uint64_t> batchSizeMinBytes;

  /// Maximum rows allowed in a concatenated batch (user configurable).
  /// When not set, cuDF's own `size_type::max()` is used.
  std::optional<int32_t> batchSizeMaxThreshold;
  // Query config key for the TopN batch size in the cuDF TopN operator.
  int32_t topNBatchSize{5};

  /// Timestamp unit for cuDF timestamp types.
  /// Can be configured via kCudfTimestampUnit with string values:
  /// "s" (seconds), "ms" (milliseconds), "us" (microseconds), "ns"
  /// (nanoseconds).
  cudf::type_id timestampUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;

  /// [Benchmark] When true, CudfHashJoinProbe returns an empty CudfVector
  /// instead of the actual join output, eliminating D2H transfer overhead.
  bool benchmarkSkipOutput{false};

  /// [Benchmark] When true, CudfHashJoinProbe logs accumulated gather time
  /// (the two cudf::gather calls in unfilteredOutput) when finished.
  bool benchmarkLogGatherTime{false};

  /// Spine deferral: adaptive defer-vs-eager. false = --boundary_hybrid
  /// always defers; true = eager until a prior execution of the same join
  /// observed match rate <= benchmarkDeferralThreshold (see DeferralStats).
  bool benchmarkDeferralAdaptive{false};
  /// Native row output at a CPU exit (2026-08-25): the row-path join emits
  /// HostRowVector (GPU-layout rows D2H'd) instead of transposing to Velox
  /// columns; results are extracted only when printed.
  bool benchmarkRowOutputNative{false};
  double benchmarkDeferralThreshold{0.5};

  /// Row pack (cpu_col_to_row): pack rows in tiles of this many rows so a
  /// tile (rows x rowWidth) stays cache-resident across the column passes.
  /// 0 = one tile per input batch (whole batch, historical behaviour).
  int32_t benchmarkPackTileRows{0};

  /// Deferred row sort exit: host-gather the deferred payload columns of
  /// each output chunk on this many threads (columns split across threads;
  /// 0/1 = the operator thread only).
  /// -1 = auto: min(48, hardware_concurrency); 0/1 = operator thread only.
  /// Selective hybrid execution: defer the payload only when the columns
  /// kept on the host are WIDER than this many bytes per row (default = the
  /// 8 B rowRef that replaces them; an equal-width swap ships the same bytes
  /// and still pays the survivors' host gather). With a key-only projection
  /// the deferred "payload" is a couple of narrow columns and the host
  /// gather costs more than the crossing it saves. 0 disables the gate.
  int32_t benchmarkDeferMinPayloadBytes{8}; // 2026-10-02: strict (>); 2026-09-17: was 48

  /// Row pack: stage the host-to-device transfer through a pinned block of
  /// this many bytes instead of one buffer sized to the whole GPU batch.
  /// The device batch is unchanged (one contiguous row store, same kernels);
  /// only the staging is chunked, so pinned memory stays bounded and the
  /// per-query page-locking cost stops scaling with the batch size.
  /// 0 = one slot per batch (historical behaviour). Default 16 MiB: at the
  /// 100K-row default GPU batch (~10 MB) a batch fits one block, so the
  /// single-copy ship is preserved; larger batches are chunked.
  int64_t benchmarkPackBlockBytes{16 << 20};

  /// 2026-09-29 simplification: the deferral stores' layouts and the CPU-exit
  /// paths are no longer configurable -- the measured-best choices are fixed
  /// in code: light per-GPU-batch probe stores with the fast (cursor +
  /// prefetch) gather; coalesced per-driver build stores; one coalesced sort
  /// store; every CPU exit of a row operator (eager, deferred, mixed sort)
  /// D2Hs rows into pinned memory and extracts Velox columns on the host
  /// (unless --row_output_native). Removed flags: boundary_light_store,
  /// boundary_fast_gather, join_deferred_scattered, sort_deferred_scattered,
  /// sort_mixed_host_rows, row_output_host_extract, probe_store_coalesce,
  /// probe_store_share_strings. Only the thread counts remain.
  ///
  /// Deferred sort: host gather threads for the deferred columns and
  /// extraction threads of the sort's CPU exit (-1 = min(48, cores)).
  int32_t benchmarkSortGatherThreads{16};
  /// 2026-10-12 (Sec 5.3 join -> sort): when the Sort's input (the join's survivors)
  /// is at most this fraction of the retained probe rows, gather the deferred payload
  /// straight from the retained batches instead of first merging (coalescing) ALL of
  /// them -- the merge costs time proportional to the probe input, not to the
  /// survivors. 0 = always merge (the behaviour before this flag).
  double benchmarkSortScatteredRatio{0.0};
  /// 2026-10-13 (Sec 5.3 join -> sort): a deferred Sort compacts its survivors'
  /// payload batch by batch as its input arrives (copy back each batch's
  /// rowRefs, gather those rows sequentially from the probe's retained store on
  /// a worker pool) instead of merging ALL retained rows after the last input.
  bool benchmarkSortCompactSurvivors{false};
  /// Worker threads of that compaction.
  int32_t benchmarkSortCompactThreads{8};
  /// Extraction threads per join driver at a CPU exit (the drivers already
  /// run in parallel).
  int32_t benchmarkRowHostExtractThreads{1};
  /// Worker threads for the deferral stores' coalesce (sort store; build
  /// stores unless benchmarkBuildCoalesceThreads >= 0).
  int32_t benchmarkCoalesceThreads{16};
  /// Threads per BUILD driver for its background coalesce (per-driver build
  /// stores run concurrently). -1 = benchmarkCoalesceThreads.
  int32_t benchmarkBuildCoalesceThreads{1};

  /// Boundary-hybrid: also defer the BUILD side's payload (ingress packs the
  /// build's join keys + rowRef only; the build's payload is retained on the
  /// host and gathered for survivors by the probe). Historical behaviour
  /// (false) packs the build side eagerly.
  bool benchmarkBoundaryBuildDefer{true};
  /// 2026-10-05: a deferral-capable join whose output feeds another join's
  /// BUILD side hands over ROWS: the probe gathers the GPU-side fields into
  /// the final output row layout (deferred fields get empty slots), the
  /// deferred payload is gathered on the host, uploaded, and written into the
  /// slots by one kernel. false = the old path (device rows -> columns, merge
  /// with the uploaded columns, build converts columns -> rows).
  bool benchmarkBuildFeedRows{true};
  /// 2026-10-05: the survivors' deferred payload is gathered straight into
  /// pinned staging in cuDF's layout (values; int32 offsets + chars) and
  /// DMA'd asynchronously, instead of Velox vectors -> Arrow -> per-buffer
  /// pageable copies. Falls back to the Arrow path for a batch whose
  /// payload has NULLs or non-flat retained columns.
  bool benchmarkDeferredPinnedUpload{true};

  /// [Benchmark] When true, CudfHashJoinProbe skips cudf::gather entirely
  /// and returns a dummy 1-row output. Use to measure gather's true e2e
  /// impact by comparing e2e with vs without this flag.
  bool benchmarkSkipGather{false};

  /// [Benchmark] When true, CudfHashJoinProbe uses row-wise warp gather
  /// instead of column-wise cudf::gather. Both sides (probe+build) are
  /// transposed to fixed-stride rows, gathered via warp-collaborative copy,
  /// then the result is discarded (skip_output semantics apply).
  bool benchmarkRowWiseGather{false};
  /// Row-wise GPU sort (branch row-sort, 2026-08-24): replace OrderBy with
  /// RowOrderBy, which sorts fixed-stride rows (keys extracted, one row
  /// gather by the permutation) and supports crossing-set (deferred) input.
  bool benchmarkRowSort{false};

  /// [Benchmark] When true AND benchmarkRowWiseGather is true, CudfFromVelox
  /// does CPU col-to-row conversion and outputs RowStoreVector.
  /// When false, CudfFromVelox uses the standard columnar Arrow->cudf path
  /// and RowHashJoinProbe/Build do GPU-side transpose.
  bool benchmarkCpuColToRow{false};

  /// [Benchmark] When true, operators emit per-batch trace lines to stdout:
  ///   TRACE <timestamp_us> <driver_id> <op_name> <event> <rows> <bytes>
  /// Use for Gantt-chart timeline reconstruction.
  bool benchmarkLogTimeline{false};

  /// [Benchmark] When true, FilterProject nodes are kept on the CPU instead
  /// of being replaced by CudfFilterProject. This pushes elementwise
  /// projections (e.g. TPC-H revenue = extendedprice*(1-discount)) to the CPU
  /// so the fused output column crosses PCIe instead of the raw inputs,
  /// reducing H2D transfer. Requires allowCpuFallback=true.
  bool benchmarkKeepProjectOnCpu{false};

  /// [Deprecated 2026-08-20] Fused-probe path removed (see exec/attic/).
  /// Field retained ONLY for stale-object ABI layout; never read.
  bool benchmarkFusedProbe{false};

  /// [Benchmark] Make the COLUMNAR probe use cudf::distinct_hash_join instead of
  /// the general cudf::hash_join. distinct_hash_join is the N:1-aware primitive
  /// (undefined if the build has duplicate keys) -- single-pass, no count phase.
  /// This is the FAIR columnar baseline for FK->PK workloads: the general join
  /// pays a two-pass count+retrieve tax (measured ~8ms fixed) that distinct
  /// avoids for free. Only applied to inner joins with no join filter (the build
  /// keys must be unique). Set it only when the workload is genuinely FK->PK.
  bool benchmarkDistinctHashJoin{false};

  /// [Deprecated 2026-08-20] Fused-probe path removed (see exec/attic/).
  /// Field retained ONLY for stale-object ABI layout; never read.
  bool benchmarkFuseSingleJoin{false};

  /// [Deprecated 2026-08-20] Fused-probe path removed (see exec/attic/).
  /// Field retained ONLY for stale-object ABI layout; never read.
  bool fusedColumnarSeed{false};

  /// [Deprecated 2026-08-20] Fused-probe path removed (see exec/attic/).
  /// Field retained ONLY for stale-object ABI layout; never read.
  bool fusedColumnarOutput{false};


  /// [Deprecated 2026-08-20] Fused-probe path removed (see exec/attic/).
  /// Field retained ONLY for stale-object ABI layout; never read.
  bool benchmarkFusedLazyPayload{false};

  /// [Benchmark] When true, a CudfBatchConcat is inserted before
  /// CudfHashJoinProbe, accumulating probe batches to batchSizeMinThreshold
  /// rows before probing. This is the "just re-batch on the GPU" alternative to
  /// row-wise gather: it decouples the join's batch size from the pipeline's,
  /// so scan/H2D can stream CPU-friendly small batches while the join still
  /// sees a GPU-friendly large one.
  ///
  /// Only the probe side is wrapped. CudfHashJoinBuild already accumulates all
  /// of its input and concatenates once in noMoreInput(), so it is effectively
  /// at unbounded batch size already and concat there would be pure copy cost.
  ///
  /// Independent of concatOptimizationEnabled, which covers aggregation only.
  bool benchmarkConcatBeforeJoin{false};

 private:
  // [Deprecated 2026-08-20] fused-probe registry; retained for ABI layout.
  std::unordered_set<std::string> fusedProbeJoinIds_;
  mutable std::mutex fusedProbeMutex_;

 public:
  /// [Benchmark] BOUNDARY-HYBRID mode (the paper's §3 single-join design):
  /// ONLY the join-key columns cross the device boundary. CudfFromVelox packs
  /// just the key columns (in join-key order) into the pinned row slot and
  /// RETAINS each input batch's full payload host-side; RowHashJoinBuild keeps
  /// a keys-only GPU row store plus a host-side payload store mapping global
  /// build row id -> (batchId, rowInBatch); RowHashJoinProbe probes on the
  /// GPU, reads back only the surviving (probe-local, build-global) id pairs,
  /// and materializes the output RowVector on the CPU from the retained
  /// batches. Requires benchmarkRowWiseGather + benchmarkCpuColToRow (the
  /// keys-only pack rides the pinned-pack path) and applies only to the
  /// non-fused RowHashJoinBuild/Probe pair (inner join, no filter,
  /// fixed-width types, N:1 probe).
  ///
  /// NOTE deliberately declared AFTER the private members: this struct is
  /// compiled into several libraries that the fast incremental rebuild
  /// (rebuild_cudf_exec.sh) does not touch. Appending at the very end keeps
  /// every pre-existing member at its old offset, so stale objects that only
  /// touch old members remain layout-compatible. The singleton instance is
  /// constructed in ToCudf.cpp, which IS rebuilt, so it has the new size.
  bool benchmarkBoundaryHybrid{false};

  /// [Benchmark] ROW-NATIVE MATCHER: replace cudf::hash_join as the single
  /// join's match-finder with RowNativeHashTable (GpuRowHashTable.cuh) — a
  /// chained N:M GPU multimap built directly over the build side's key row
  /// store and probed with keys read straight from the probe row store. No
  /// key extraction to columnar buffers on either side (the extract_keys
  /// step does not run; keyBuffers/hashJoin are not built). Applies to BOTH
  /// the standard GPU-resident RowHashJoinProbe (pair lists feed the row
  /// gather) and the boundary-hybrid probe (pair lists feed the id D2H +
  /// host gather). Requires benchmarkRowWiseGather; incompatible with
  /// benchmarkFusedProbe (the fused path keeps its own N:1 table).
  ///
  /// NOTE appended at the very end for the same stale-object layout reason
  /// as benchmarkBoundaryHybrid above.
  bool benchmarkRowTable{false};

  /// [Benchmark] COMPOSITE-KEY RANGE PACKING for the row-native matcher
  /// (benchmarkRowTable): at table-build time, compute per-key min/max over
  /// the build side and, when the combined bit-width fits 64 bits, pack the
  /// K key columns into ONE uint64 word ((v_k - min_k) << shift_k, the
  /// Eiger/GpuFusedProbe scheme). Hash, fingerprint, and verify then operate
  /// on the single packed word; probe keys outside the build range are
  /// rejected before hashing. No effect for single-key joins or when the
  /// ranges do not fit. NOTE appended at the very end for the same
  /// stale-object layout reason as benchmarkBoundaryHybrid above.
  bool benchmarkRowTablePackKeys{true};

  /// [Benchmark] (2026-12-13) PER-PHASE WALL TIMERS for the single-join
  /// breakdown: hash-table construction ("hashBuildHostNanos"), match finding
  /// ("probeMatcherHostNanos") and output gather ("probeGatherHostNanos"),
  /// emitted by BOTH the columnar CudfHashJoin and the row-native RowHashJoin.
  /// Host timestamps; a stream synchronize closes each phase so that an
  /// asynchronous kernel is charged to the phase that launched it. Off by
  /// default because of those extra syncs (compare the end-to-end time with
  /// and without the flag before using a breakdown). Appended at the very end
  /// for the same stale-object layout reason as benchmarkBoundaryHybrid.
  bool benchmarkPhaseTimers{false};

  /// [Benchmark] (2026-12-13) Columnar CudfHashJoinProbe probes on the
  /// DRIVER'S OWN stream instead of the shared build stream (upstream runs
  /// every driver's inner_join on the build stream and makes that stream
  /// wait for each driver's gather). Diagnostic for the single-join
  /// breakdown: isolates the cost of that sharing from the cost of the cuDF
  /// probe itself. The build stream is drained once before the first probe.
  /// Inner joins only (their output paths end with a stream synchronize, so
  /// the build table cannot be freed under an in-flight gather).
  bool benchmarkProbeOwnStream{false};

  /// [Benchmark] (2026-12-13) CONTROL for the stream-sharing finding: the
  /// row-native RowHashJoinProbe runs its matcher on the shared BUILD stream
  /// and couples the two streams with the same three events as upstream's
  /// CudfHashJoinProbe (build stream waits for the probe input; probe stream
  /// waits for the join; build stream waits for this driver's gather). Shows
  /// what upstream's stream discipline costs the row-native join. Standard
  /// (non-deferred) probe path only.
  bool benchmarkRowProbeBuildStream{false};

  /// [Benchmark] (2026-12-13) Diagnostic: CudfHashJoinProbe keeps probing on
  /// the shared build stream but does NOT make the build stream wait for its
  /// gather. Separates probe-behind-probe queueing from probe-behind-gather
  /// queueing. Safe for inner joins without a filter (the output path ends
  /// with a stream synchronize).
  bool benchmarkNoGatherEvent{false};

  /// [Benchmark] (2026-12-14) Conversion-site experiment: with the row-wise
  /// design, the ingest packs the CPU batch COLUMN-major into the pinned slot
  /// (the --cpu_col_to_row columnar path: one pinned DMA, no from_arrow) and
  /// the row join transposes it to rows ON THE GPU (transposeToRows), instead
  /// of packing rows on the CPU. Fixed-width crossings only: a string column
  /// makes the columnar pinned pack fall back to merge + from_arrow.
  bool benchmarkGpuTranspose{false};

  /// [Benchmark] (2026-12-14) Strongest-columnar ingest: the column-major
  /// pinned pack (--cpu_col_to_row on a columnar consumer, or
  /// --gpu_transpose) also takes VARCHAR/VARBINARY columns (int32 offsets +
  /// chars staged in the same pinned slot), DICTIONARY children over a flat
  /// null-free base (packed through the indices), and children whose nulls
  /// buffer holds no NULL. Without it any of these makes the batch fall back
  /// to merge + from_arrow. Row-major packs are unchanged.
  bool benchmarkColPackFull{false};

  /// [Benchmark] (2026-12-14) Strongest-columnar exit: CudfToVelox copies each
  /// column of the output table D2H into a pinned staging slot (strings: the
  /// offsets first, then the chars once their size is known) and fills the
  /// Velox vectors from there, instead of to_arrow_host + Arrow import.
  /// Null-free fixed-width and string columns only; anything else falls back
  /// to the Arrow path (counted in toVeloxPinnedFallback).
  bool benchmarkPinnedExit{false};

  /// [Benchmark] (2026-12-14) Columnar crossing at the row join's CPU exit:
  /// a RowHashJoinProbe followed by CudfToVelox transposes its output rows to
  /// cuDF columns on the GPU (makeColumnarOutput) and lets CudfToVelox do the
  /// exit (with benchmarkPinnedExit: pinned per-column D2H), instead of D2H'ing
  /// rows and extracting Velox columns on the host. Ignored under
  /// --boundary_hybrid (deferred payload needs the host exit).
  bool benchmarkRowExitColumnar{false};

  /// [Benchmark] (2026-12-15) Row-major pinned pack with non-temporal stores:
  /// pack GLOBAL tiles of 64 rows (fewer for rows > 1 KB) into a thread-local
  /// cache-resident buffer, then stream each tile to the pinned slot with
  /// 32-byte non-temporal stores (+ sfence before the DMA). Removes the
  /// read-for-ownership of the strided column-at-a-time stores (pack
  /// microbenchmark: 0.6-1.0x of a plain column copy vs 1.3-2.0x without).
  /// Row layout and bytes are unchanged; falls back to the plain pack if the
  /// slot is not 32-byte aligned (stat fromVeloxPackNtUnaligned).
  bool benchmarkPackNt{false};

  /// [Benchmark] (2026-12-22) Non-inner join types in the row-native join:
  /// LEFT SEMI (filter), ANTI, RIGHT SEMI (filter) and RIGHT OUTER joins
  /// without a join filter run as RowHashJoinBuild/Probe (they need
  /// benchmarkRowTable). Off: only inner joins take the row path and the
  /// other types stay with the cuDF join, as before 2026-12-22.
  bool benchmarkRowJoinTypes{true};

  /// [Benchmark] (2026-12-22) Rows per output batch of the end-of-probe pass
  /// of a row-native RIGHT SEMI / RIGHT OUTER join (the build rows it
  /// emits). 0 = as many rows as fit in 1 GiB of output rows. A small value
  /// forces many batches (test knob).
  int32_t benchmarkRowJoinFinalChunkRows{0};
};

} // namespace facebook::velox::cudf_velox
