# Tensor View

[![Build](https://github.com/kuchta-martin/tensor-view/actions/workflows/build.yml/badge.svg)](https://github.com/kuchta-martin/tensor-view/actions/workflows/build.yml)

A C++20 header-only library for N-dimensional tensors with non-owning, strided views.

Developed as a semester project for [PA2 – Programming and Algorithmics 2](https://fit.cvut.cz/) at FIT CTU Prague.  
**Progtest score: 6.00 / 6.00** (full marks across both parts).

---

## The Problem

Represent a compile-time-ranked tensor of arbitrary element type and provide *views* into it — contiguous or strided slices that share memory with the source tensor.  
The challenge: a single generic `slice()` method that accepts any mix of `CRange`, `CRangeRev`, and fixed integer indices, deduces the view rank at compile time, and lets the caller write through the view back to the original data.

---

## Design

```
include/
  range.hpp   – CRange (forward slice), CRangeRev (reverse slice)
  tensor.hpp  – NestedInitList, CTensor<T,DIM>, CTensorView<T,DIM>
src/
  main.cpp    – smoke tests + write-through demo
```

### Key design decisions

| Decision | Rationale |
|---|---|
| Header-only templates | `CTensor` and `CTensorView` are fully generic — no `.cpp` is possible |
| `constexpr` rank deduction in `slice()` | `viewDIM = DIM_ - (std::is_integral_v<Args> + ...)` counts fixed indices at compile time, so the returned `CTensorView` has the correct rank as a type |
| Strided `int` step array | A single `(pointer, sizes[], steps[])` triple covers forward ranges, reverse ranges, and fixed-index projections uniformly |
| `processArgs` variadic recursion | Each argument type is handled with `if constexpr`, dispatching on `CRange`, `CRangeRev`, or integer without virtual dispatch |
| `NestedInitList<T,N>` | Builds the `initializer_list<initializer_list<...>>` type recursively so the constructor accepts natural brace-initialization |
| Non-owning raw pointer in `CTensorView` | Zero-copy; write-through to the source tensor is intentional and demonstrated |

### Slice argument types

| Argument | Effect on that dimension |
|---|---|
| `CRange(lo, hi)` | Forward slice — view index 0 maps to tensor index `lo` |
| `CRangeRev(hi, lo)` | Reverse slice — view index 0 maps to tensor index `hi`, step is negative |
| Integer `k` | Fixed index — dimension is eliminated from the view |
| *(omitted)* | Full range taken without restriction |

---

## Build

Requires a C++20 compiler and CMake ≥ 3.16.

```bash
cmake -S . -B build
cmake --build build
./build/tensor-view
```

Compiled with `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` — **zero warnings**.

### Manual (no CMake)

```bash
clang++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Iinclude \
        src/main.cpp -o tensor-view
```

---

## Usage

```cpp
CTensor<int, 2> mat{{1, 2, 3}, {4, 5, 6}};

// Forward slice — rows 0..1, columns 1..2
auto v = mat.slice(CRange(0, 1), CRange(1, 2));
std::cout << v;
// {
//   {2, 3},
//   {5, 6}
// }

// Fix first dimension, take a column
auto col = mat.slice(CRange(0, 1), 2);
std::cout << col;   // {3, 6}

// Reverse slice (3D tensor, dim 0 reversed, dim 1 fixed)
CTensor<int, 3> t{ /* ... */ };
auto rev = t.slice(CRangeRev(2, 0), 1);

// Write-through: modifying a view modifies the source tensor
v(0, 0) = 99;
assert(mat(0, 1) == 99);
```

---

## Author

Martin Kuchta — FIT CTU Prague, 1st year  
[github.com/kuchta-martin](https://github.com/kuchta-martin)
