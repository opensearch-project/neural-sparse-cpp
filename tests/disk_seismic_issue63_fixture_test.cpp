/**
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made under
 * the Apache-2.0 license or a compatible open source license.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <filesystem>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nsparse/disk_seismic_index.h"
#include "nsparse/id_selector.h"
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

void expect_fully_consumed(std::istream& in, const std::string& path) {
    ASSERT_FALSE(in.fail()) << path << ": missing or malformed number";
    in >> std::ws;
    ASSERT_TRUE(in.eof()) << path << ": unexpected trailing data";
}

void load_queries(const std::string& path, FixtureCSR* csr) {
    std::ifstream in(path);
    ASSERT_TRUE(in.is_open()) << path;

    offset_t nnz = 0;
    in >> csr->n >> nnz;
    ASSERT_TRUE(in && csr->n > 0 && nnz > 0) << path;

    csr->indptr.resize(static_cast<size_t>(csr->n) + 1);
    csr->indices.resize(nnz);
    csr->values.resize(nnz);

    for (auto& value : csr->indptr) in >> value;
    for (auto& value : csr->indices) in >> value;
    for (auto& value : csr->values) in >> value;

    ASSERT_NO_FATAL_FAILURE(expect_fully_consumed(in, path));

    ASSERT_EQ(csr->indptr.front(), 0);
    ASSERT_EQ(csr->indptr.back(), nnz);
    ASSERT_TRUE(std::is_sorted(csr->indptr.begin(), csr->indptr.end()));

    for (const auto index : csr->indices) {
        ASSERT_LT(index, 64);
    }
}

void load_expected(const std::string& path, ExpectedResults* expected) {
    std::ifstream in(path);
    ASSERT_TRUE(in.is_open()) << path;

    idx_t query_count = 0;
    in >> query_count >> expected->k;
    ASSERT_TRUE(in && query_count > 0 && expected->k > 0) << path;

    expected->labels.assign(query_count,
                            std::vector<idx_t>(expected->k, 0));
    expected->scores.assign(query_count,
                            std::vector<float>(expected->k, 0.0F));

    for (idx_t q = 0; q < query_count; ++q) {
        for (int j = 0; j < expected->k; ++j) {
            in >> expected->labels[q][j] >> expected->scores[q][j];
        }
    }

    ASSERT_NO_FATAL_FAILURE(expect_fully_consumed(in, path));
}

void check_historical_fixture(const std::string& index_file,
                              const std::string& expected_file,
                              const std::string& index_path_override = "") {
    const std::string dir = NSPARSE_ISSUE63_FIXTURE_DIR;
    FixtureCSR queries;
    ExpectedResults expected;

    ASSERT_NO_FATAL_FAILURE(load_queries(dir + "/queries.csr", &queries));
    ASSERT_NO_FATAL_FAILURE(
        load_expected(dir + "/" + expected_file, &expected));

    ASSERT_EQ(expected.labels.size(), static_cast<size_t>(queries.n));

    std::string index_path = index_path_override.empty()
                             ? dir + "/" + index_file
                             : index_path_override;
    std::unique_ptr<Index> index(
        read_index(index_path.data(), IndexIoFlag::kUseMmap));
    ASSERT_NE(index, nullptr);

    const int k = expected.k;
    std::vector<float> distances(static_cast<size_t>(queries.n) * k);
    std::vector<idx_t> labels(static_cast<size_t>(queries.n) * k);

    DiskSeismicSearchParameters params(/*cut=*/25, /*k_prime=*/64);
    index->search(queries.n, queries.indptr.data(), queries.indices.data(),
                  queries.values.data(), k, distances.data(), labels.data(),
                  &params);

    constexpr float tolerance = 1e-4F;

    for (idx_t q = 0; q < queries.n; ++q) {
        const size_t offset = static_cast<size_t>(q) * k;

        // Compare scores against the historical expected results.
        for (int j = 0; j < k; ++j) {
            EXPECT_NEAR(distances[offset + j], expected.scores[q][j],
                        tolerance)
                << index_file << ", query " << q << ", rank " << j;
        }

        // Re-score the returned docs through the exact path. Every
        // (label, score) pair must come back unchanged.
        SetIDSelector selector(static_cast<size_t>(k), labels.data() + offset);
        DiskSeismicSearchParameters exact_params(/*cut=*/25, /*k_prime=*/64);
        exact_params.set_id_selector(&selector);

        const offset_t begin = queries.indptr[q];
        const offset_t row[2] = {0, queries.indptr[q + 1] - begin};

        std::vector<float> exact_distances(k);
        std::vector<idx_t> exact_labels(k);

        index->search(1, row, queries.indices.data() + begin,
                      queries.values.data() + begin, k, exact_distances.data(),
                      exact_labels.data(), &exact_params);

        std::vector<std::pair<idx_t, float>> block_hits;
        std::vector<std::pair<idx_t, float>> exact_hits;

        for (int j = 0; j < k; ++j) {
            block_hits.emplace_back(labels[offset + j], distances[offset + j]);
            exact_hits.emplace_back(exact_labels[j], exact_distances[j]);
        }

        std::sort(block_hits.begin(), block_hits.end());
        std::sort(exact_hits.begin(), exact_hits.end());

        EXPECT_EQ(block_hits, exact_hits) << index_file << ", query " << q;
    }
}

TEST(DiskSeismicIssue63Fixture, ReadsHistoricalDseiV1) {
    check_historical_fixture("fixture.dsei", "expected-dsei.txt");
}

TEST(DiskSeismicIssue63Fixture, ReadsHistoricalDssqV1) {
    check_historical_fixture("fixture.dssq", "expected-dssq.txt");
}
TEST(DiskSeismicIssue63Fixture, IgnoresATrailingLuceneFooter) {
    const std::string dir = NSPARSE_ISSUE63_FIXTURE_DIR;

    const std::array<unsigned char, 16> footer = {
        0xC0, 0x28, 0x93, 0xE8, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    };

    for (const auto& fixture :
         {std::pair{"fixture.dsei", "expected-dsei.txt"},
          std::pair{"fixture.dssq", "expected-dssq.txt"}}) {
        const std::filesystem::path source = dir + "/" + fixture.first;
        const std::filesystem::path copy =
            std::filesystem::temp_directory_path() /
            (std::string("nsparse-issue63-") + fixture.first + "-footer");

        std::filesystem::copy_file(
            source, copy, std::filesystem::copy_options::overwrite_existing);

        {
            std::ofstream out(copy, std::ios::binary | std::ios::app);
            ASSERT_TRUE(out.is_open());
            out.write(reinterpret_cast<const char*>(footer.data()),
                      static_cast<std::streamsize>(footer.size()));
            ASSERT_TRUE(out.good());
        }

        check_historical_fixture(fixture.first, fixture.second, copy.string());

        std::filesystem::remove(copy);
    }
}

}  // namespace
}  // namespace nsparse
