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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/benchmarks/CudfTpchBenchmark.h"
#include "velox/experimental/cudf/benchmarks/GpuSynthQueryBuilder.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTableHandle.h"
#include "velox/experimental/cudf/exec/CudfConversion.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"

#include <experimental/cudf/connectors/hive/CudfHiveConnector.h>

#include <gflags/gflags.h>

#include <iostream>

DECLARE_int64(max_coalesced_bytes);
DECLARE_string(max_coalesced_distance_bytes);
DECLARE_int32(parquet_prefetch_rowgroups);

using namespace facebook::velox;
using namespace facebook::velox::common::testutil;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::dwio::common;

DEFINE_uint64(
    cudf_chunk_read_limit,
    0,
    "Output table chunk read limit for cudf::parquet_chunked_reader.");

DEFINE_uint64(
    cudf_pass_read_limit,
    0,
    "Pass read limit for cudf::parquet_chunked_reader.");

DEFINE_int32(
    cudf_gpu_batch_size_rows,
    100000,
    "Preferred output batch size in rows for cudf operators.");

DEFINE_uint64(
    cudf_local_exchange_buffer_size,
    1UL << 30,
    "Maximum buffered bytes per local exchange before applying backpressure.");

// Hybrid-layout fork: scans stay on the CPU by default (the CPU does
// data-reductive work; only key-centric operators run on the GPU).
DEFINE_bool(velox_cudf_table_scan, false, "Enable cuDF table scan");
DEFINE_bool(
    cudf_hive_use_buffered_input,
    true,
    "Use BufferedInputDataSource instead of KvikIO for cuDF Hive reads");

// ---- Hybrid-layout / whole-query-deferral arms (see DESIGN-whole-query-
// deferral.md). Mirrors VeloxCudfJoinBench's flag -> CudfConfig mapping so
// query-level runs and the single-join bench share one vocabulary. ----
DEFINE_string(
    design,
    "",
    "2026-09-29: evaluated configuration preset -- v (Velox-cuDF), vr (row-native "
    "crossing + HashJoin/Sort; CPU exits extract Velox columns on the host), vrd "
    "(vr + payload deferral). Sets only flags left at their defaults.");
DEFINE_bool(gpu, true,
    "Register the cuDF operator replacements. false = pure CPU Velox in the "
    "SAME binary (same scan path), the apples-to-apples baseline.");
DEFINE_bool(row_wise, false,
    "Row-wise GPU joins (RowHashJoinBuild/Probe over fixed-stride row "
    "stores) instead of the columnar cudf::hash_join operators.");
DEFINE_bool(cpu_col_to_row, false,
    "With --row_wise: CPU-side pinned pack into row stores (no GPU "
    "transpose).");
DEFINE_bool(boundary_hybrid, false,
    "Boundary-hybrid: only join keys cross the boundary; payloads stay "
    "host-resident and are gathered for survivors. Implies --row_wise "
    "--cpu_col_to_row.");
DEFINE_bool(row_sort, false,
            "Row-wise GPU sort: OrderBy nodes run as RowOrderBy.");
DEFINE_bool(row_table, false,
    "Row-native chained matcher (RowNativeHashTable) instead of "
    "cudf::hash_join inside the row-wise join operators.");
DEFINE_int32(row_join_final_chunk_rows, 0,
    "Rows per output batch of the end-of-probe pass of a row-native right "
    "semi / right outer join; 0 = as many as fit in 1 GiB (test knob).");
DEFINE_bool(row_join_types, true,
    "With --row_table: semi, anti, right semi and right outer joins without "
    "a join filter also run in the row-native join. false = inner joins "
    "only (the other types stay with the cuDF join).");
DEFINE_bool(
    row_output_native,
    false,
    "Row-path CPU exit emits HostRowVector (native GPU row layout, D2H only) "
    "instead of transposing to Velox columns; extracted only when printed.");
DEFINE_bool(deferral_adaptive, false,
    "With --boundary_hybrid: eager until a prior repeat observed match "
    "rate <= --deferral_threshold at the adjacent join (DeferralStats).");
DEFINE_double(deferral_threshold, 0.5, "Adaptive deferral match-rate bound.");
DEFINE_double(
    sort_scattered_ratio,
    0.0,
    "Deferred sort after a join: gather survivors' payload from the retained "
    "batches (no full merge) when sort rows <= ratio * retained rows; 0 = off.");
DEFINE_bool(
    sort_compact_survivors,
    false,
    "Deferred sort after a join: compact the survivors' payload batch by batch "
    "as the sort's input arrives (no merge of all retained rows).");
DEFINE_int32(
    sort_compact_threads,
    8,
    "Worker threads of --sort_compact_survivors.");
DEFINE_int32(
    pack_block_mb,
    16,
    "Row pack: stage H2D through a pinned block of this many MiB (0 = one "
    "pinned buffer per GPU batch). The device batch is unchanged.");
DEFINE_int32(
    defer_min_payload_bytes,
    8,
    "Selective hybrid execution: defer only when the host-retained "
    "columns are WIDER than this many bytes per row (0 = always defer). "
    "Default 8 = the rowRef width: a payload must be wider than the rowRef "
    "that replaces it (2026-10-02; was 'at least', 2026-09-17: was 48).");
DEFINE_int32(
    sort_gather_threads,
    16,
    "Deferred row sort: threads for the per-chunk host gather of deferred "
    "payload columns (0/1 = operator thread only).");
DEFINE_bool(
    boundary_build_defer,
    true,
    "Boundary-hybrid: defer the BUILD side payload too (keys + rowRef cross; "
    "payload retained on the host, gathered for survivors).");
DEFINE_bool(
    build_feed_rows,
    true,
    "Boundary-hybrid: a join feeding another join's BUILD side emits rows; "
    "deferred payload is uploaded and written into the rows' slots (false = "
    "columnar hand-over, re-converted by the build).");
DEFINE_bool(
    deferred_pinned_upload,
    true,
    "Deferred payload materialized for a GPU consumer: host gather straight "
    "into pinned staging + async H2D (false = Velox vectors -> Arrow -> "
    "pageable copies).");
DEFINE_int32(
    build_coalesce_threads,
    1,
    "Coalesce threads per build driver (per-driver build stores); -1 = "
    "--coalesce_threads.");
DEFINE_int32(
    coalesce_threads,
    16,
    "Deferral stores (sort, per-driver build): worker threads for the "
    "column-parallel coalesce (1 = sequential).");
DEFINE_int32(
    row_host_extract_threads,
    1,
    "Host extraction at a join's CPU exit: threads per join driver.");
DEFINE_int32(
    pack_tile_rows,
    0,
    "Row pack: rows per cache tile (0 = whole input batch). Keep tile x "
    "rowWidth within L2 so column-at-a-time scatter stays cache-resident.");
DEFINE_bool(row_table_pack_keys, true,
    "With --row_table: composite-key range packing when the ranges fit.");
DEFINE_bool(keep_project_on_cpu, true,
    "Keep FilterProject nodes on the CPU (elementwise projections such as "
    "revenue = price*(1-discount) are computed before the boundary).");
DEFINE_int32(concat_agg_rows, 0,
    "With --concat_agg and/or --concat_join: explicit concat target rows "
    "(0 = use cudf_gpu_batch_size_rows). Both concats share one target "
    "(CudfConfig::batchSizeMinThreshold).");
DEFINE_bool(concat_agg, false,
    "Upstream concatOptimizationEnabled: CudfBatchConcat before every cuDF "
    "aggregation AND (since upstream 08c2e67d0) before every cuDF hash-join "
    "probe. Row probes are not re-batched by this switch (see --concat_join).");
DEFINE_bool(concat_join, false,
    "Columnar arm: insert CudfBatchConcat before each probe (GPU re-batch "
    "to --concat_agg_rows if set, else cudf_gpu_batch_size_rows).");
DEFINE_bool(log_gather_time, false,
    "Emit matcher/gather/boundary phase timings as operator stats.");
DEFINE_bool(phase_timers, false,
    "Single-join breakdown (2026-12-13): host wall timers for hash-table "
    "build / match / gather in CudfHashJoin and RowHashJoin, each phase "
    "closed by a stream sync.");
DEFINE_bool(cudf_probe_own_stream, false,
    "NO-OP since the 2026-12-22 rebase: upstream (2e1026b98) removed the "
    "shared build stream, so every cuDF probe runs on its driver's stream.");
DEFINE_bool(row_probe_build_stream, false,
    "Row arm (control): run RowHashProbe on the shared build stream with "
    "upstream's cross-stream events.");
DEFINE_bool(cudf_no_gather_event, false,
    "NO-OP since the 2026-12-22 rebase (no shared build stream upstream).");
DEFINE_bool(gpu_transpose, false,
    "Row arm (conversion site): pack the CPU batch column-major into pinned "
    "staging and transpose to rows on the GPU instead of packing rows on the "
    "CPU (fixed-width crossings only).");
DEFINE_bool(col_pack_full, false,
    "Column-major pinned pack also handles strings, dictionary children and "
    "all-valid null buffers (strongest-columnar ingest).");
DEFINE_bool(cudf_pinned_exit, false,
    "CudfToVelox: per-column D2H into pinned staging + direct Velox fill "
    "instead of to_arrow_host (strongest-columnar exit).");
DEFINE_bool(pack_nt, false,
    "Row-major pinned pack: build 64-row tiles in a cache-resident buffer and "
    "stream them to the pinned slot with non-temporal stores.");
DEFINE_bool(row_exit_columnar, false,
    "Row join at a CPU exit: transpose rows -> cuDF columns on the GPU and "
    "exit through CudfToVelox (columnar crossing at both ends).");
DEFINE_bool(cudf_distinct_join, false,
    "NOT PORTED to the 2026-12-22 upstream rebase (rejected at startup).");
DEFINE_int32(batch_size, 0,
    "Engine output batch rows (preferred/max); 0 = Velox default (1024).");
DEFINE_string(pinned_pack_sync, "auto",
    "velox.cudf.pinned_pack_sync for the row-wise pack (auto|sync|async).");
DEFINE_bool(streaming_groupby, true,
    "Upstream cudf.streaming_groupby_enabled for FINAL grouped aggregations (persistent\n"
    "    libcudf hash table across batches). On for every design (2026-10-08 rebase).");

DEFINE_bool(
    cudf_hive_preload_column_chunks,
    false,
    "Load column chunks while preloading cuDF Hive splits");

DEFINE_bool(
    cudf_hive_serialize_io_requests,
    false,
    "Serialize I/O submissions to prevent interleaving between concurrent splits");

DEFINE_string(
    cudf_properties,
    "",
    "Path to a properties file for CudfConfig. Each line should be key=value "
    "(e.g. cudf.memory_resource=async). See CudfConfig for available keys.");

std::shared_ptr<facebook::velox::exec::test::TpchQueryBuilder>
CudfTpchBenchmark::makeQueryBuilder() const {
  return std::make_shared<facebook::velox::cudf_velox::GpuSynthQueryBuilder>(
      toFileFormat(FLAGS_data_format));
}

void CudfTpchBenchmark::initialize() {
  if (!FLAGS_cudf_properties.empty()) {
    cudf_velox::CudfConfig::getInstance().initialize(
        cudf_velox::loadPropertiesFile(FLAGS_cudf_properties));
  }

  TpchBenchmark::initialize();

  if (FLAGS_velox_cudf_table_scan) {
    connector::ConnectorRegistry::global().erase(
        facebook::velox::exec::test::kHiveConnectorId);

    auto cudfHiveConfigurationValues =
        std::unordered_map<std::string, std::string>();
    cudfHiveConfigurationValues
        [cudf_velox::connector::hive::CudfHiveConfig::kMaxChunkReadLimit] =
            std::to_string(FLAGS_cudf_chunk_read_limit);
    cudfHiveConfigurationValues
        [cudf_velox::connector::hive::CudfHiveConfig::kMaxPassReadLimit] =
            std::to_string(FLAGS_cudf_pass_read_limit);
    cudfHiveConfigurationValues[cudf_velox::connector::hive::CudfHiveConfig::
                                    kAllowMismatchedCudfHiveSchemas] =
        std::to_string(true);
    cudfHiveConfigurationValues
        [cudf_velox::connector::hive::CudfHiveConfig::kUseBufferedInput] =
            std::to_string(FLAGS_cudf_hive_use_buffered_input);
    cudfHiveConfigurationValues
        [cudf_velox::connector::hive::CudfHiveConfig::kPreloadColumnChunks] =
            std::to_string(FLAGS_cudf_hive_preload_column_chunks);
    cudfHiveConfigurationValues
        [cudf_velox::connector::hive::CudfHiveConfig::kSerializeIoRequests] =
            std::to_string(FLAGS_cudf_hive_serialize_io_requests);
    auto cudfHiveProperties = std::make_shared<const config::ConfigBase>(
        std::move(cudfHiveConfigurationValues));

    cudf_velox::connector::hive::CudfHiveConnectorFactory cudfHiveFactory;
    auto cudfHiveConnector = cudfHiveFactory.newConnector(
        facebook::velox::exec::test::kHiveConnectorId,
        cudfHiveProperties,
        ioExecutor_.get());
    connector::ConnectorRegistry::global().insert(
        cudfHiveConnector->connectorId(), cudfHiveConnector);
  }

  // Upstream removed --cudf_memory_resource/--cudf_memory_percent/
  // --cudf_debug_enabled; their defaults (async, 50, false) are the
  // CudfConfig defaults, as in the paper runs.

  // ---- Designs (2026-09-29): one flag per evaluated configuration ----
  if (!FLAGS_design.empty()) {
    auto preset = [](const char* name, const char* value) {
      gflags::CommandLineFlagInfo info;
      VELOX_CHECK(
          gflags::GetCommandLineFlagInfo(name, &info), "unknown flag {}", name);
      if (info.is_default) { // an explicit flag still overrides the preset
        gflags::SetCommandLineOption(name, value);
      }
    };
    VELOX_CHECK(
        FLAGS_design == "v" || FLAGS_design == "vr" || FLAGS_design == "vrd",
        "--design must be v, vr or vrd, got '{}'",
        FLAGS_design);
    preset("gpu", "true");
    if (FLAGS_design != "v") {
      preset("row_wise", "true");
      preset("cpu_col_to_row", "true");
      preset("row_table", "true");
      preset("row_sort", "true");
    }
    if (FLAGS_design == "vrd") {
      preset("boundary_hybrid", "true");
      preset("deferral_adaptive", "true");
    }
  }

  // ---- Hybrid-layout arms ----
  auto& cfg = cudf_velox::CudfConfig::getInstance();
  if (FLAGS_boundary_hybrid) {
    FLAGS_row_wise = true;
    FLAGS_cpu_col_to_row = true;
  }
  cfg.benchmarkRowWiseGather = FLAGS_row_wise;
  cfg.benchmarkCpuColToRow = FLAGS_cpu_col_to_row;
  cfg.benchmarkBoundaryHybrid = FLAGS_boundary_hybrid;
  cfg.benchmarkRowTable = FLAGS_row_table;
  cfg.benchmarkRowJoinTypes = FLAGS_row_join_types;
  cfg.benchmarkRowJoinFinalChunkRows = FLAGS_row_join_final_chunk_rows;
  cfg.benchmarkRowSort = FLAGS_row_sort;
  cfg.benchmarkRowTablePackKeys = FLAGS_row_table_pack_keys;
  cfg.benchmarkKeepProjectOnCpu = FLAGS_keep_project_on_cpu;
  cfg.benchmarkDeferralAdaptive = FLAGS_deferral_adaptive;
  cfg.benchmarkRowOutputNative = FLAGS_row_output_native;
  cfg.benchmarkDeferralThreshold = FLAGS_deferral_threshold;
  cfg.benchmarkPackTileRows = FLAGS_pack_tile_rows;
  cfg.benchmarkDeferMinPayloadBytes = FLAGS_defer_min_payload_bytes;
  cfg.benchmarkPackBlockBytes =
      static_cast<int64_t>(FLAGS_pack_block_mb) * 1024 * 1024;
  cfg.benchmarkSortGatherThreads = FLAGS_sort_gather_threads;
  cfg.benchmarkSortScatteredRatio = FLAGS_sort_scattered_ratio;
  cfg.benchmarkSortCompactSurvivors = FLAGS_sort_compact_survivors;
  cfg.benchmarkSortCompactThreads = FLAGS_sort_compact_threads;
  cfg.benchmarkRowHostExtractThreads = FLAGS_row_host_extract_threads;
  cfg.benchmarkCoalesceThreads = FLAGS_coalesce_threads;
  cfg.benchmarkBuildCoalesceThreads = FLAGS_build_coalesce_threads;
  cfg.benchmarkBoundaryBuildDefer = FLAGS_boundary_build_defer;
  cfg.benchmarkBuildFeedRows = FLAGS_build_feed_rows;
  cfg.benchmarkDeferredPinnedUpload = FLAGS_deferred_pinned_upload;
  // Every run records its effective settings (the gate checks this line).
  std::cout << "EFFECTIVE_CONFIG design=" << (FLAGS_design.empty() ? "-" : FLAGS_design)
            << " gpu=" << FLAGS_gpu << " row_wise=" << cfg.benchmarkRowWiseGather
            << " cpu_col_to_row=" << cfg.benchmarkCpuColToRow
            << " row_table=" << cfg.benchmarkRowTable
            << " row_join_types=" << cfg.benchmarkRowJoinTypes
            << " row_sort=" << cfg.benchmarkRowSort
            << " boundary_hybrid=" << cfg.benchmarkBoundaryHybrid
            << " deferral_adaptive=" << cfg.benchmarkDeferralAdaptive
            << " boundary_build_defer=" << cfg.benchmarkBoundaryBuildDefer
            << " build_feed_rows=" << cfg.benchmarkBuildFeedRows
            << " deferred_pinned_upload=" << cfg.benchmarkDeferredPinnedUpload
            << " row_output_native=" << cfg.benchmarkRowOutputNative
            << " coalesce_threads=" << cfg.benchmarkCoalesceThreads
            << " build_coalesce_threads=" << cfg.benchmarkBuildCoalesceThreads
            << " sort_gather_threads=" << cfg.benchmarkSortGatherThreads
            << " sort_scattered_ratio=" << cfg.benchmarkSortScatteredRatio
            << " sort_compact_survivors=" << cfg.benchmarkSortCompactSurvivors
            << " sort_compact_threads=" << cfg.benchmarkSortCompactThreads
            << " row_host_extract_threads=" << cfg.benchmarkRowHostExtractThreads
            << " deferral_threshold=" << cfg.benchmarkDeferralThreshold
            << " defer_min_payload_bytes=" << cfg.benchmarkDeferMinPayloadBytes
            << " gpu_batch_rows=" << FLAGS_cudf_gpu_batch_size_rows
            << " streaming_groupby=" << FLAGS_streaming_groupby
            << " phase_timers=" << FLAGS_phase_timers
            << " cudf_distinct_join=" << FLAGS_cudf_distinct_join
            << " cudf_probe_own_stream=" << FLAGS_cudf_probe_own_stream
            << " row_probe_build_stream=" << FLAGS_row_probe_build_stream
            << " cudf_no_gather_event=" << FLAGS_cudf_no_gather_event
            << " gpu_transpose=" << FLAGS_gpu_transpose
            << " col_pack_full=" << FLAGS_col_pack_full
            << " cudf_pinned_exit=" << FLAGS_cudf_pinned_exit
            << " row_exit_columnar=" << FLAGS_row_exit_columnar
            << " pack_nt=" << FLAGS_pack_nt
            << " concat_agg=" << FLAGS_concat_agg
            << " concat_join=" << FLAGS_concat_join
            << " concat_rows=" << FLAGS_concat_agg_rows
            << std::endl;
  cfg.benchmarkLogGatherTime = FLAGS_log_gather_time;
  cfg.benchmarkPhaseTimers = FLAGS_phase_timers;
  VELOX_USER_CHECK(
      !FLAGS_cudf_distinct_join,
      "--cudf_distinct_join is not ported to the 2026-12-22 upstream rebase");
  cfg.benchmarkDistinctHashJoin = FLAGS_cudf_distinct_join;
  cfg.benchmarkProbeOwnStream = FLAGS_cudf_probe_own_stream;
  cfg.benchmarkRowProbeBuildStream = FLAGS_row_probe_build_stream;
  cfg.benchmarkNoGatherEvent = FLAGS_cudf_no_gather_event;
  cfg.benchmarkGpuTranspose = FLAGS_gpu_transpose;
  cfg.benchmarkColPackFull = FLAGS_col_pack_full;
  cfg.benchmarkPinnedExit = FLAGS_cudf_pinned_exit;
  cfg.benchmarkRowExitColumnar = FLAGS_row_exit_columnar;
  cfg.benchmarkPackNt = FLAGS_pack_nt;
  cfg.benchmarkConcatBeforeJoin = FLAGS_concat_join;
  cfg.concatOptimizationEnabled = FLAGS_concat_agg;
  if (FLAGS_concat_agg) {
    // Concat target: explicit --concat_agg_rows, else aligned with the GPU
    // batch size (the default 100K would re-batch to SMALLER than the
    // conversion already produces).
    cfg.batchSizeMinThreshold = FLAGS_concat_agg_rows > 0
        ? FLAGS_concat_agg_rows
        : FLAGS_cudf_gpu_batch_size_rows;
  }
  if (FLAGS_concat_join) {
    // 2026-12-15: honour an explicit --concat_agg_rows, so a small crossing
    // batch can be re-batched to a large probe batch on the GPU (before: the
    // target was always the crossing batch size, i.e. a no-op re-batch).
    cfg.batchSizeMinThreshold = FLAGS_concat_agg_rows > 0
        ? FLAGS_concat_agg_rows
        : FLAGS_cudf_gpu_batch_size_rows;
  }
  // Scans/filters/projects stay on the CPU; the per-operator fallback is
  // what lets the plan mix CPU and GPU operators.
  cfg.allowCpuFallback = true;

  // Enable cuDF operators
  cfg.streamingGroupbyEnabled = FLAGS_streaming_groupby;
  if (FLAGS_gpu) {
    cudf_velox::registerCudf();
    cudf_velox::registerPrestoFunctions(
        cudf_velox::CudfConfig::getInstance().functionNamePrefix);
  }

  queryConfigs_[facebook::velox::cudf_velox::CudfFromVelox::kGpuBatchSizeRows] =
      std::to_string(FLAGS_cudf_gpu_batch_size_rows);
  queryConfigs_[core::QueryConfig::kMaxLocalExchangeBufferSize] =
      std::to_string(FLAGS_cudf_local_exchange_buffer_size);
  queryConfigs_[facebook::velox::cudf_velox::CudfFromVelox::kPinnedPackSync] =
      FLAGS_pinned_pack_sync;
  if (FLAGS_batch_size > 0) {
    const auto bs = std::to_string(FLAGS_batch_size);
    queryConfigs_["preferred_output_batch_rows"] = bs;
    queryConfigs_["max_output_batch_rows"] = bs;
    queryConfigs_["preferred_output_batch_bytes"] =
        std::to_string(1ULL << 30);
  }
}

std::shared_ptr<config::ConfigBase>
CudfTpchBenchmark::makeConnectorProperties() {
  auto cfg = TpchBenchmark::makeConnectorProperties();
  using CudfHiveCfg = cudf_velox::connector::hive::CudfHiveConfig;

  // CuDF-specific properties.
  cfg->set(
      CudfHiveCfg::kMaxChunkReadLimit,
      std::to_string(FLAGS_cudf_chunk_read_limit));
  cfg->set(
      CudfHiveCfg::kMaxPassReadLimit,
      std::to_string(FLAGS_cudf_pass_read_limit));
  cfg->set(
      CudfHiveCfg::kUseBufferedInput,
      std::to_string(FLAGS_cudf_hive_use_buffered_input));
  cfg->set(
      CudfHiveCfg::kPreloadColumnChunks,
      std::to_string(FLAGS_cudf_hive_preload_column_chunks));
  cfg->set(
      CudfHiveCfg::kSerializeIoRequests,
      std::to_string(FLAGS_cudf_hive_serialize_io_requests));
  cfg->set(CudfHiveCfg::kAllowMismatchedCudfHiveSchemas, "true");

  return cfg;
}

std::vector<std::shared_ptr<connector::ConnectorSplit>>
CudfTpchBenchmark::listSplits(
    const std::string& path,
    int32_t numSplitsPerFile,
    const exec::test::TpchPlan& plan) {
  // TODO (dm): Figure out a way to enforce 1 split per file in
  // CudfHiveDataSource outside of this benchmark
  if (FLAGS_velox_cudf_table_scan) {
    // TODO (dm): Instead of this, we can maybe use
    // makeHiveConnectorSplits(vector<shared_ptr<TempFilePath>>&
    // filePaths)
    std::vector<std::shared_ptr<connector::ConnectorSplit>> result;
    auto temp = HiveConnectorTestBase::makeHiveConnectorSplits(
        path, 1, plan.dataFileFormat);
    for (auto& i : temp) {
      result.push_back(i);
    }
    return result;
  }

  return TpchBenchmark::listSplits(path, numSplitsPerFile, plan);
}

void CudfTpchBenchmark::shutdown() {
  if (FLAGS_gpu) {
    cudf_velox::unregisterCudf();
  }
  TpchBenchmark::shutdown();
}

int main(int argc, char** argv) {
  std::string kUsage(
      "This program benchmarks TPC-H queries. Run 'velox_cudf_tpch_benchmark -helpon=TpchBenchmark' for available options.\n");
  gflags::SetUsageMessage(kUsage);
  folly::Init init{&argc, &argv, false};
  benchmark = std::make_unique<CudfTpchBenchmark>();
  tpchBenchmarkMain();
}
