
/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nsparse/disk_seismic_index.h"
#include "nsparse/disk_seismic_scalar_quantized_index.h"
#include "nsparse/index.h"
#include "nsparse/io/index_io.h"
#include "nsparse/seismic_common.h"
#include "nsparse/types.h"
#include "nsparse/utils/scalar_quantizer.h"

namespace {

using namespace nsparse;

constexpr int kDim = 400;
constexpr int kK = 10;

struct CSR {
    idx_t n = 0;
    std::vector<offset_t> indptr;
    std::vector<term_t> indices;
    std::vector<float> values;
};

// Same random corpus generation as the repository tests.
CSR make_corpus(idx_t rows, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nnz_dist(5, 25);
    std::uniform_int_distribution<int> term_dist(0, kDim - 1);
    std::uniform_real_distribution<float> val_dist(0.05F, 1.0F);

    CSR c;
    c.n = rows;
    c.indptr.push_back(0);

    for (idx_t r = 0; r < rows; ++r) {
        std::set<int> terms;
        const int nnz = nnz_dist(rng);

        while (static_cast<int>(terms.size()) < nnz) {
            terms.insert(term_dist(rng));
        }

        for (const int t : terms) {
            c.indices.push_back(static_cast<term_t>(t));
            c.values.push_back(val_dist(rng));
        }

        c.indptr.push_back(
            static_cast<offset_t>(c.indices.size()));
    }

    return c;
}

// Save CSR in the text format read by this utility.
void save_csr(const CSR& csr, const std::string& path) {
    std::ofstream out(path);

    if (!out) {
        throw std::runtime_error("Cannot create: " + path);
    }

    out << csr.n << " " << csr.indices.size() << "\n";

    for (auto x : csr.indptr) out << x << " ";
    out << "\n";

    for (auto x : csr.indices) out << x << " ";
    out << "\n";

    for (auto x : csr.values) out << x << " ";
    out << "\n";

    if (!out) {
        throw std::runtime_error("Error writing: " + path);
    }
}

void build_and_write(
    Index& index,
    const CSR& corpus,
    const std::string& path) {

    index.add(
        corpus.n,
        corpus.indptr.data(),
        corpus.indices.data(),
        corpus.values.data());

    index.build();

    std::string mutable_path = path;
    write_index(&index, mutable_path.data());
}

void write_expected(
    const std::string& index_file,
    const CSR& queries,
    const std::string& output_file) {

    std::string mutable_path = index_file;

    std::unique_ptr<Index> index(
        read_index(
            mutable_path.data(),
            IndexIoFlag::kUseMmap));

    if (!index) {
        throw std::runtime_error(
            "Cannot read index: " + index_file);
    }

    std::vector<float> distances(
        static_cast<size_t>(queries.n) * kK);

    std::vector<idx_t> labels(
        static_cast<size_t>(queries.n) * kK);

    DiskSeismicSearchParameters params(10, 32);

    index->search(
        queries.n,
        queries.indptr.data(),
        queries.indices.data(),
        queries.values.data(),
        kK,
        distances.data(),
        labels.data(),
        &params);

    std::ofstream out(output_file);

    if (!out) {
        throw std::runtime_error(
            "Cannot create: " + output_file);
    }

    out << queries.n << " " << kK << "\n";

    for (size_t i = 0; i < labels.size(); ++i) {
        out << labels[i] << " " << distances[i] << "\n";
    }

    if (!out) {
        throw std::runtime_error(
            "Error writing: " + output_file);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error(
                "Usage: fixture_generator <output_directory>");
        }

        const std::filesystem::path output_dir(argv[1]);
        std::filesystem::create_directories(output_dir);

        // Same corpus and queries as the repository test.
        const CSR corpus = make_corpus(1500, 1);
        const CSR queries = make_corpus(40, 2);

        // Save input CSR files.
        save_csr(corpus, (output_dir / "corpus.csr").string());
        save_csr(queries, (output_dir / "queries.csr").string());

        const SeismicClusterParameters params{
            .lambda = 32,
            .beta = 8,
            .alpha = 0.4F,
            .batch_clustering = {},
            .seed = 42
        };

        // Build Disk Seismic Index.
        DiskSeismicIndex dsei(kDim, params);

        build_and_write(
            dsei,
            corpus,
            (output_dir / "fixture.dsei").string());

        // Build Disk Seismic Scalar Quantized Index.
        DiskSeismicScalarQuantizedIndex dssq(
            QuantizerType::QT_8bit,
            0.0F,
            1.0F,
            params,
            kDim);

        build_and_write(
            dssq,
            corpus,
            (output_dir / "fixture.dssq").string());

        // Generate expected search results.
        write_expected(
            (output_dir / "fixture.dsei").string(),
            queries,
            (output_dir / "expected-dsei.txt").string());

        write_expected(
            (output_dir / "fixture.dssq").string(),
            queries,
            (output_dir / "expected-dssq.txt").string());

        std::cout << "Fixture generation completed successfully.\n";
        std::cout << "Output directory: " << output_dir << "\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
