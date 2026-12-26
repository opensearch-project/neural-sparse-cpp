# Disk SEISMIC v1, page-aligned blocks (neural-sparse-cpp 2da4627)

Written by neural-sparse-cpp commit
`2da4627f3c54bf961bb460a857cf4f2e44d80a47` (#55).

neural-search pins that commit as `jni/external/neural-sparse-cpp` in
3.9.0.0, 3.10.0.0 and 3.10.1.0 (opensearch-project/neural-search#2005),
so the DSSQ inside every `idmap,disk_seismic_sq` index those releases
write has this layout.

This tree's writer no longer produces it: since #60 it packs blocks
(`page_size` 8), and the format version is still 1.

**Immutable.** Never edit, regenerate, recompress or replace the data
files here. A fixture for another layout or producing commit goes in
a new directory.

## Files

Data files are checked in as `<name>.gz`; CMake unpacks the files used
by the tests into the build tree.

| File | Contents |
|---|---|
| `fixture.dsei` | `DiskSeismicIndex`: DSEI v1, dim 64, 400 docs, float values |
| `fixture.dssq` | `DiskSeismicScalarQuantizedIndex`: DSSQ v1, 8-bit, vmin 0, vmax 1 |
| `queries.csr` | 20 queries of 2–5 terms |
| `expected-dsei.txt`, `expected-dssq.txt` | Historical top-10 results: `n k`, then `n*k` lines of `label score` |

`.csr` files are text: `n nnz`, then `indptr[n+1]`, `indices[nnz]`
and `values[nnz]`.

Both indexes have an inline forward index with `page_size` 4096 and
256 blocks. Block offsets are multiples of 4096 from the start of the
section body, not from the start of the file. The inline header's
padding bytes [4,8) are zero, and there are no remainder rows.

The files are bare: no `IDMapIndex` wrapper and no Lucene footer.
neural-search writes `idmap,disk_seismic_sq` with vmax 3.0 by default,
and never DSEI.

## Parameters

- Build: `SeismicClusterParameters{lambda=25, beta=4, alpha=0.4, seed=42}`.
  The DSSQ index also uses `QT_8bit`, vmin 0, vmax 1.
- Search: `DiskSeismicSearchParameters(cut=25, k_prime=64)`, k=10,
  no selector. At these values every block of every query term is
  scored, so the top-10 equals exact search apart from ties. Which
  tied labels fill the 10th slot can depend on traversal order and
  the standard library, so compare modulo ties.

Not covered: the IDMP wrapper, remainder rows, filtered search with
more than k ids, the DSSQ query-range override
(`DiskSeismicSQSearchParameters`), and non-zero inline-header padding.

Original generation environment: not independently recorded.
The fixture files were verified against neural-sparse-cpp commit
`2da4627f3c54bf961bb460a857cf4f2e44d80a47`.
