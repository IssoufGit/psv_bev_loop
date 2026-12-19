# Third-party code

Two small libraries are vendored here so the repository builds offline and without
extra installation steps. Only the source files we need are kept.

## DBoW3 (`thirdparty/DBoW3`)
- Upstream: https://github.com/rmsalinas/DBow3
- Commit: `1cc587bbfc08c0adb0ea2d00d81ad6cd4103ce39`
- Kept: `src/` (library sources) and `LICENSE.txt` (BSD). The 100 MB example ORB vocabulary,
  utils and tests are not included.
- Local changes: none.
- Built by our top-level `CMakeLists.txt` as the static library `psv_dbow3`
  (DBoW3's own CMake is not used).

## srrg_hbst (`thirdparty/srrg_hbst`)
- Upstream: https://gitlab.com/srrg-software/srrg_hbst
- Commit: `00faba728cdb78a298775107e71aff956db21902`
- Kept: `srrg_hbst/types/*.hpp` (header-only) and `LICENSE` (BSD-2).
- Local change (one line, `srrg_hbst/types/binary_tree.hpp`):
  `std::pair<uint64_t, ObjectType>` -> `std::pair<const uint64_t, ObjectType>`.
  The allocator element type of a `std::map` must be `std::pair<const Key, T>`; recent
  libstdc++/libc++ reject the original line at compile time.
