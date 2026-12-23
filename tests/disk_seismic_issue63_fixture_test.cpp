/**
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>

#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "nsparse/disk_seismic_index.h"
#include "nsparse/disk_seismic_scalar_quantized_index.h"
#include "nsparse/index.h"
#include "nsparse/io/index_io.h"
#include "nsparse/types.h"

namespace nsparse {
namespace {

struct FixtureCSR {
    idx_t n = 0;
    std::vector<offset_t> indptr;
    std::vector<term_t> indices;
    std::vector<float> values;
};

struct ExpectedResults {
    int k = 0;
    std::vector<std::vector<idx_t>> labels;
    std::vector<std::vector<float>> scores;
};

FixtureCSR load_queries(const std::string& path) {
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << path;

    FixtureCSR csr;
    size_t nnz = 0;
    in >> csr.n >> nnz;

    csr.indptr.resize(static_cast<size_t>(csr.n) + 1);
    csr.indices.resize(nnz);
    csr.values.resize(nnz);

    for (auto& value : csr.indptr) in >> value;
    for (auto& value : csr.indices) in >> value;
    for (auto& value : csr.values) in >> value;

    EXPECT_TRUE(in.good() || in.eof());
    return csr;
}

ExpectedResults load_expected(const std::string& path) {
    std::ifstream in(path);
    EXPECT_TRUE(in.good()) << path;

    size_t query_count = 0;
    ExpectedResults result;
    in >> query_count >> result.k;

    result.labels.resize(query_count);
    result.scores.resize(query_count);

    for (size_t q = 0; q < query_count; ++q) {
        for (int j = 0; j < result.k; ++j) {
            idx_t label;
            float score;
            in >> label >> score;
            result.labels[q].push_back(label);
            result.scores[q].push_back(score);
        }
    }
    EXPECT_TRUE(in.good() || in.eof());
    return result;
}

void check_historical_fixture(const std::string& index_file,
                              const std::string& expected_file) {
    const std::string dir = NSPARSE_ISSUE63_FIXTURE_DIR;
    const FixtureCSR queries = load_queries(dir + "/queries.csr");
    const ExpectedResults expected = load_expected(dir + "/" + expected_file);

    ASSERT_EQ(queries.n, expected.labels.size());

    std::string index_path = dir + "/" + index_file;
    std::unique_ptr<Index> index(
        read_index(index_path.data(), IndexIoFlag::kUseMmap));
    ASSERT_NE(index, nullptr);

    const int k = expected.k;
    std::vector<float> distances(static_cast<size_t>(queries.n) * k);
    std::vector<idx_t> labels(static_cast<size_t>(queries.n) * k);

    DiskSeismicSearchParameters params(25, 64);
    index->search(queries.n, queries.indptr.data(), queries.indices.data(),
                  queries.values.data(), k, distances.data(), labels.data(),
                  &params);

    constexpr float tolerance = 1e-4F;

    for (idx_t q = 0; q < queries.n; ++q) {
        const size_t offset = static_cast<size_t>(q) * k;
        const float cutoff = expected.scores[q].back();

        // Scores must agree rank-wise. IDs may differ only at the tied
        // top-k boundary, so require all strictly-above-cutoff IDs.
        for (int j = 0; j < k; ++j) {
            EXPECT_NEAR(distances[offset + j], expected.scores[q][j],
                        tolerance)
                << index_file << ", query " << q << ", rank " << j;

            EXPECT_GE(distances[offset + j], cutoff - tolerance)
                << index_file << ", query " << q << ", rank " << j;
        }

        for (int j = 0; j < k; ++j) {
            if (expected.scores[q][j] <= cutoff + tolerance) continue;

            EXPECT_NE(std::find(labels.begin() + offset,
                                labels.begin() + offset + k,
                                expected.labels[q][j]),
                      labels.begin() + offset + k)
                << index_file << ", query " << q
                << " missing non-tied historical result "
                << expected.labels[q][j];
        }
    }
}

TEST(DiskSeismicIssue63Fixture, ReadsHistoricalDseiV1) {
    check_historical_fixture("fixture.dsei", "expected-dsei.txt");
}

TEST(DiskSeismicIssue63Fixture, ReadsHistoricalDssqV1) {
    check_historical_fixture("fixture.dssq", "expected-dssq.txt");
}

}  // namespace
}  // namespace nsparse
