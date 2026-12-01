# Vine Android ARM64 NEON Port

## Source

Adapted from the uploaded Vine source archive, top-level source revision directory:
`1c36fc910c088d394d41f1371bb453ca60038173`.

## Network files

The source Makefile defaults to two external network files:

- `net59.vn` from `vine-chess/vine-networks/main/value/net59.vn`
- `net23.pn` from `vine-chess/vine-networks/main/policy/net23.pn`

The Android workflow downloads both files explicitly, verifies their raw byte sizes against the ARM64 NEON network structures, then lets the original Makefile embed both files using the existing `INCBIN` implementation. The uploaded artifact contains only the executable; no external network files are needed at runtime.

Expected raw sizes:

- `net59.vn`: 25,224,784 bytes
- `net23.pn`: 41,234,256 bytes

## ARM NEON changes

`src/util/simd.hpp` now has NEON implementations for:

- signed 16-bit pairwise multiply-add (`madd_epi16`)
- rounded high-half signed 16-bit multiplication (`mulhi_round_epi16`)
- signed-16 to unsigned-8 saturating pack (`packus`)
- unsigned-byte by signed-byte dot accumulation (`dpbusd`)
- 16-bit and float32 min/max
- float32 fused multiply-add

The previous NEON `madd_epi16` paired low-half products with high-half products by lane. It now pairwise-adds adjacent products to match the x86 `_mm_madd_epi16` semantics.

The `dpbusd` implementation has two AArch64 paths. The DotProd build uses `SDOT` after centering unsigned activations around zero and adding the exact `128 * sum(weights)` correction. The baseline NEON path widens unsigned activations and signed weights before multiplication, then pairwise-widens the sums into four 32-bit lanes. The workflow artifact uses the DotProd path and therefore requires an ARM64 processor with the DotProd extension; the Makefile also retains a baseline NEON target for broader compatibility.

## Build

Workflow path: `.github/workflows/android.yml`

- Android NDK r27c, API 24
- `aarch64-linux-android24-clang++`
- `build=neon-dotprod` selects `-march=armv8.2-a+dotprod` and avoids `-march=native`
- `build=neon` remains available as a baseline AArch64 NEON build (`-march=armv8-a+simd`)
- `-mtune=cortex-a76` for compilation
- static C++ runtime and 16 KiB maximum page size supplied as link-only flags
- 16 KiB maximum ELF load-page size
- engine-only artifact with embedded value and policy networks

## Verification boundary

The workflow verifies ELF machine/type/interpreter, PT_LOAD alignment, absence of `libc++_shared.so`, and presence of expected NEON mnemonics. A successful GitHub Actions run is still required to confirm the NDK build. Actual Android/DroidFish runtime and playing-strength verification must be performed separately on-device.

## Network attribution

The value and policy weights are fetched from the separate official `vine-chess/vine-networks` repository. That repository identifies its contents as licensed under Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0). The workflow places the repository license and a network attribution notice alongside the executable in the uploaded artifact. Check the applicable ShareAlike terms before redistributing the embedded-network binary; the engine source's GPL-3.0 license and the network repository's CC BY-SA 4.0 license are separate notices, not a statement that the licenses are interchangeable.
