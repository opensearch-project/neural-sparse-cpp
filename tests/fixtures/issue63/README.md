# Issue #63: Historical disk-seismic v1 fixtures

These immutable fixtures were generated using neural-sparse-cpp at
OpenSearch/neural-search commit:

`2da4627f3c54bf961bb460a857cf4f2e44d80a47`

They contain historical page-aligned v1 DSEI and DSSQ indexes
(dimensions: 64, documents: 400), 20 query vectors, and the
historical top-10 search results for both index types.

The compressed files are checked-in test data. The CMake test
configuration unpacks them into the build directory.

**Do not regenerate or overwrite these fixtures in place.**

If a replacement fixture is ever required, generate it separately
using the historical commit, verify its results, and review the
binary changes independently before replacing these files.

The fixture corpus contains 400 deterministic sparse vectors. Each document
has 2–5 non-zero terms, with values selected from `0.25`, `0.5`, `0.75`,
and `1.0`. The corpus and query data use fixed seeds; search parameters are
`lambda=25`, `beta=4`, `alpha=0.4`, and seed `42`.
