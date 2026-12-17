# Memory mapping: disk-backed designs {#memory_mapping}

[TOC]

## A design larger than the memory

A memory-mapped matrix lives in a file on disk, and the operating system pages the parts in use into
memory. The library binds such a file exactly as it binds an Eigen matrix, so every selector, every
T-solver, the scalers, the low-memory regression engines and the clustering accept one. That is how
a sparse regression problem with five million variables was solved on a laptop
\cite scheidt2023bigtrex. The file holds the matrix as raw doubles in column-major order, the layout
of Eigen, of R and of Fortran-ordered NumPy arrays, without a header.

The file is memory-mapped through Boost.Interprocess \cite gaztanaga2008interprocess, the library of
the Boost C++ Libraries for memory-mapped files and shared memory. The library binds any buffer, in
memory or in a file, so the selectors never see where the design lives, as Figure 1 shows.

\image html memory_agnostic.png "Figure 1: A design in memory and a design in a file reach the same implementation through one zero-copy view." width=90%

## Creating and opening a memory-mapped matrix

The class `MemoryMappedMatrix`, a template on the scalar type and `MemoryMappedMatrix<double>` here,
creates or opens a file with its dimensions and the access mode. Its `get_map()` is an `Eigen::Map`
of the file, a zero-copy view that reads and writes the file, so assigning an Eigen matrix to the
`Eigen::Map` writes the file. The headers and names of this page:

\snippet{trimleft} memory_mapping.cpp includes

A small helper breaks long messages into lines of at most 90 characters:

\snippet{trimleft} memory_mapping.cpp helpers

\snippet{trimleft} memory_mapping.cpp create
\output{memory_mapping.create.txt}

The handle supports the element access one needs to inspect and to edit the file, and the
`Eigen::Map` gives the block access of Eigen. Reading through the `Eigen::Map` touches the pages of the
file, and the library never copies the design. A file opened in `AccessMode::READ_ONLY` refuses element
writes with an exception.

\snippet{trimleft} memory_mapping.cpp access
\output{memory_mapping.access.txt}

## From a matrix to a closed file

`from_matrix()` writes an Eigen matrix into a file in one call and returns the handle, opened in
`AccessMode::READ_WRITE`. It replaces a file that exists. `create()` allocates a new file of zeros
and refuses a file that exists unless `overwrite = true`, while the constructor opens such a file as
it is. `info()` returns the facts of the handle in a `MemoryMappedMatrixInfo`, with the filename, the
dimensions, the size in bytes, the access mode and whether the handle is open.

`close()` writes the pages back to the file and releases the memory mapping before the destructor
would. The handle then still answers its facts, and every access to the data throws an exception.
Windows can refuse to replace or remove a file that an open handle maps, so a handle is closed before its
file is replaced or removed.
`unlink()` releases the memory mapping and removes the file, and it returns whether a file was removed.
An `Eigen::Map` that was handed out before is no longer valid after either call, so a selector or a
T-solver that holds one is finished first.

\snippet{trimleft} memory_mapping.cpp lifecycle
\output{memory_mapping.lifecycle.txt}

## Streaming a design into the file

A design that does not fit in memory is written column by column. The file is raw doubles in
column-major order, so writing one column after another with an output stream produces it.

\snippet{trimleft} memory_mapping.cpp stream
\output{memory_mapping.stream.txt}

A design is also written through the handle, block by block, with `write_block()`. The written pages
stay in memory until the operating system has written them to the file. `release_residency()` writes
them at once and lets the system drop the pages from memory (on Windows the call only writes them),
while the handle and its `Eigen::Map` views stay valid and the next read loads the data from the file
again.

\snippet{trimleft} memory_mapping.cpp blocks
\output{memory_mapping.blocks.txt}

## Selectors on a memory-mapped design

The selectors take the `Eigen::Map` of the handle where they take `X`. A selector centers and scales
the design in place and restores it when `select()` returns, so the file must be open in
`AccessMode::READ_WRITE` (the page on \ref no_copies "working without data copies" has the contract).

\snippet{trimleft} memory_mapping.cpp select
\output{memory_mapping.select.txt}

The same holds for `TRexDASelector`, `TRexGVSSelector`, `TRexScreeningSelector`, `TRexBiobankScreeningSelector`,
`TRexSPCASelector` and `TRexTikhonovSelector`. `TRexControl::use_memory_mapping = true` additionally keeps the
dummy matrices of the random experiments in memory-mapped files under the temporary directory, which
`TempDirManager::set_custom_temp_dir()` moves (otherwise the folder of `TMPDIR`), for the case where
\f$K \cdot L\f$ dummy columns do not fit either.

One file serves one selector at a time. Do not run several selectors on the same file at the same
time under `ScalingMode::L2` or `ScalingMode::ZSCORE`, neither through a second handle in one
process nor in several processes. Each of them rewrites the file while it runs, so it would
standardize data that another one has already changed, and the selections come out wrong. The same
holds for T-solvers with `normalize = true` or `intercept = true`. The next section shows how
several processes use one design at once.

### A read-only file

The default mode `AccessMode::READ_WRITE` serves every use and is the one the examples of this guide
work with. A file opened in `AccessMode::READ_ONLY` serves where nothing is written into it. For the
selectors that is `ScalingMode::NONE`, under which a selector takes the design as supplied. The file then
holds the design the selector works on, centered and scaled beforehand, and `normalize_design()` applies
exactly the preprocessing of the selector. `get_map()` of a
read-only handle throws, because its `Eigen::Map` can be written. `get_map_for(writes)` picks the
`Eigen::Map` from what the caller states, `get_map()` for a writer and `get_reader_map()` for a reader,
and `writes_design()` answers the question for a scaling mode. A write through `get_reader_map()` into a
read-only file ends the process. Several processes can share one read-only file, because none of them
writes into it.

\snippet{trimleft} memory_mapping.cpp readonly
\output{memory_mapping.readonly.txt}

`TRexSPCASelector` centers the design in every run, so it needs `AccessMode::READ_WRITE` under every scaling
mode.

## T-solvers and ML methods

A T-solver binds a memory-mapped `X` and a memory-mapped `D` as it binds a matrix in memory, the
scalers transform the file in place, the low-memory engines of the regressions read it in place, and
the clustering accepts it as data. The access mode follows the same rule as for the selectors. A
T-solver with `normalize = true` or `intercept = true` and the scalers write into the file and need
`AccessMode::READ_WRITE`, while a T-solver with both options off and the fits of the regressions only
read it and take a read-only file, for `X` and for `D`.
`TSolverOptions::writes_design()` tells the two kinds of solver apart.

\snippet{trimleft} memory_mapping.cpp solver
\output{memory_mapping.solver.txt}

## When it pays

A memory-mapped design pays when the design does not fit into memory, when several solvers share one
design and the working set should be loaded once, and when a design is produced by a streaming process
and read afterwards. For a design that fits comfortably in memory an Eigen matrix is faster, since no
paging happens. Memory-mapped files are never read into the process heap by the library, so the memory
footprint of a run is the library's working data, see `get_memory_bytes()` on the T-solvers. The example
program removes its folder of memory-mapped files at the end, after the handles are gone.

## Examples

The [TRexSelector_Examples](https://github.com/trexselector/TRexSelector_Examples/tree/main)
repository holds runnable demos and Monte Carlo studies of memory-mapped designs, with their results
and a README per demo, in
[R](https://github.com/trexselector/TRexSelector_Examples/tree/main/R/memory_mapping/demo_memory_mapping),
[Python](https://github.com/trexselector/TRexSelector_Examples/tree/main/Python/memory_mapping/demo_memory_mapping)
and
[C++](https://github.com/trexselector/TRexSelector_Examples/tree/main/cpp/memory_mapping/demo_memory_mapping).