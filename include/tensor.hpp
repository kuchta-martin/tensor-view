#pragma once

#include "range.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// ── Forward declaration ───────────────────────────────────────────────────────

template <typename T_, std::size_t DIM_>
class CTensorView;

// ── NestedInitList — builds initializer_list<initializer_list<...>> type ─────

template <typename T, std::size_t N>
struct NestedInitList {
    using type = std::initializer_list<typename NestedInitList<T, N - 1>::type>;
};

template <typename T>
struct NestedInitList<T, 1> {
    using type = std::initializer_list<T>;
};

// ── CTensor ───────────────────────────────────────────────────────────────────

template <typename T_, std::size_t DIM_>
class CTensor {
public:
    // Constructs a DIM_-dimensional tensor filled with value v.
    template <typename... Sizes>
    CTensor(const T_& v, Sizes... sizes) {
        static_assert(sizeof...(sizes) == DIM_, "argument count must match DIM_");
        m_Sizes = {static_cast<std::size_t>(sizes)...};
        std::size_t n = 1;
        for (const auto& s : m_Sizes) n *= s;
        m_Data = std::vector<T_>(n, v);
    }

    // Constructs a tensor from a nested initializer list.
    CTensor(typename NestedInitList<T_, DIM_>::type init) : m_Sizes{} {
        parseData<DIM_>(init);
    }

    // Element access — throws std::out_of_range if any index is out of bounds.
    template <typename... Idx>
    T_& operator()(Idx... idx) {
        static_assert(sizeof...(idx) == DIM_, "argument count must match DIM_");
        std::array<std::size_t, DIM_> indexes = {static_cast<std::size_t>(idx)...};
        std::size_t flat = 0;
        for (std::size_t k = 0; k < DIM_; ++k) {
            if (indexes[k] >= m_Sizes[k]) throw std::out_of_range("index out of range");
            std::size_t step = 1;
            for (std::size_t j = k + 1; j < DIM_; ++j) step *= m_Sizes[j];
            flat += indexes[k] * step;
        }
        return m_Data[flat];
    }

    // Creates a CTensorView with the given dimension constraints.
    template <typename... Args>
    auto slice(Args... args) {
        constexpr std::size_t viewDIM = DIM_ - (std::is_integral_v<Args> + ...);
        T_* ptr = m_Data.data();
        std::array<std::size_t, viewDIM> vSizes{};
        std::array<int,         viewDIM> vSteps{};
        std::size_t tDim = 0, vIdx = 0;
        processArgs(ptr, vSizes.data(), vSteps.data(), tDim, vIdx, args...);
        return CTensorView<T_, viewDIM>(ptr, vSizes, vSteps);
    }

    friend std::ostream& operator<<(std::ostream& os, const CTensor<T_, DIM_>& t) {
        print<DIM_>(os, t.m_Data.data(), t.m_Sizes, 0);
        return os;
    }

private:
    // ── slice helpers ──────────────────────────────────────────────────────

    template <typename First, typename... Rest>
    void processArgs(T_*& ptr, std::size_t* vSizes, int* vSteps,
                     std::size_t& tDim, std::size_t& vIdx,
                     First first, Rest... rest) {
        int step = 1;
        for (std::size_t j = tDim + 1; j < DIM_; ++j)
            step *= static_cast<int>(m_Sizes[j]);

        if constexpr (std::is_integral_v<First>) {
            if (first < 0 || static_cast<std::size_t>(first) >= m_Sizes[tDim])
                throw std::out_of_range("index out of range");
            ptr += first * step;
        } else if constexpr (std::is_same_v<First, CRange>) {
            if (first.m_To >= m_Sizes[tDim])
                throw std::out_of_range("range out of bounds");
            ptr += static_cast<int>(first.m_From) * step;
            vSizes[vIdx] = first.m_To - first.m_From + 1;
            vSteps[vIdx] = step;
            ++vIdx;
        } else {
            // CRangeRev
            if (first.m_To >= m_Sizes[tDim])
                throw std::out_of_range("range out of bounds");
            ptr += static_cast<int>(first.m_From) * step;
            vSizes[vIdx] = first.m_From - first.m_To + 1;
            vSteps[vIdx] = -step;
            ++vIdx;
        }
        ++tDim;
        processArgs(ptr, vSizes, vSteps, tDim, vIdx, rest...);
    }

    void processArgs(T_*& /*ptr*/, std::size_t* vSizes, int* vSteps,
                     std::size_t& tDim, std::size_t& vIdx) {
        while (tDim < DIM_) {
            int step = 1;
            for (std::size_t j = tDim + 1; j < DIM_; ++j)
                step *= static_cast<int>(m_Sizes[j]);
            vSizes[vIdx] = m_Sizes[tDim];
            vSteps[vIdx] = step;
            ++vIdx;
            ++tDim;
        }
    }

    // ── print ──────────────────────────────────────────────────────────────

    template <std::size_t N>
    static void print(std::ostream& os, const T_* data,
                      const std::array<std::size_t, DIM_>& sizes, int indent) {
        if constexpr (N == 1) {
            os << std::string(static_cast<std::size_t>(indent), ' ') << '{';
            for (std::size_t i = 0; i < sizes[DIM_ - 1]; ++i) {
                os << data[i];
                if (i < sizes[DIM_ - 1] - 1) os << ", ";
            }
            os << '}';
        } else {
            os << std::string(static_cast<std::size_t>(indent), ' ') << "{\n";
            for (std::size_t i = 0; i < sizes[DIM_ - N]; ++i) {
                std::size_t block = 1;
                for (std::size_t j = DIM_ - N + 1; j < DIM_; ++j) block *= sizes[j];
                print<N - 1>(os, data + i * block, sizes, indent + 2);
                if (i < sizes[DIM_ - N] - 1) os << ",";
                os << '\n';
            }
            os << std::string(static_cast<std::size_t>(indent), ' ') << "}";
        }
    }

    // ── parseData ─────────────────────────────────────────────────────────

    template <std::size_t N>
    void parseData(typename NestedInitList<T_, N>::type init) {
        if (m_Sizes[DIM_ - N]) {
            if (m_Sizes[DIM_ - N] != init.size())
                throw std::invalid_argument("jagged initializer list");
        } else {
            m_Sizes[DIM_ - N] = init.size();
        }
        if constexpr (N == 1) {
            for (const auto& elem : init) m_Data.push_back(elem);
        } else {
            for (const auto& inner : init) parseData<N - 1>(inner);
        }
    }

    std::vector<T_>             m_Data;
    std::array<std::size_t, DIM_> m_Sizes;
};

// ── CTensorView ───────────────────────────────────────────────────────────────

template <typename T_, std::size_t DIM_>
class CTensorView {
public:
    CTensorView(T_* data,
                const std::array<std::size_t, DIM_>& sizes,
                const std::array<int,          DIM_>& steps)
        : m_Data(data), m_Sizes(sizes), m_Steps(steps) {}

    // Element access — throws std::out_of_range if any index is out of bounds.
    template <typename... Idx>
    T_& operator()(Idx... idx) {
        static_assert(sizeof...(idx) == DIM_, "argument count must match DIM_");
        std::array<std::size_t, DIM_> indexes = {static_cast<std::size_t>(idx)...};
        int offset = 0;
        for (std::size_t k = 0; k < DIM_; ++k) {
            if (indexes[k] >= m_Sizes[k]) throw std::out_of_range("index out of range");
            offset += static_cast<int>(indexes[k]) * m_Steps[k];
        }
        return m_Data[offset];
    }

    friend std::ostream& operator<<(std::ostream& os, const CTensorView<T_, DIM_>& v) {
        print<DIM_>(os, v.m_Data, v.m_Sizes, v.m_Steps, 0);
        return os;
    }

private:
    template <std::size_t N>
    static void print(std::ostream& os, const T_* data,
                      const std::array<std::size_t, DIM_>& sizes,
                      const std::array<int,          DIM_>& steps,
                      int indent) {
        if constexpr (N == 1) {
            os << std::string(static_cast<std::size_t>(indent), ' ') << '{';
            for (std::size_t i = 0; i < sizes[DIM_ - 1]; ++i) {
                os << data[static_cast<int>(i) * steps[DIM_ - 1]];
                if (i < sizes[DIM_ - 1] - 1) os << ", ";
            }
            os << '}';
        } else {
            os << std::string(static_cast<std::size_t>(indent), ' ') << "{\n";
            for (std::size_t i = 0; i < sizes[DIM_ - N]; ++i) {
                print<N - 1>(os, data + static_cast<int>(i) * steps[DIM_ - N],
                             sizes, steps, indent + 2);
                if (i < sizes[DIM_ - N] - 1) os << ",";
                os << '\n';
            }
            os << std::string(static_cast<std::size_t>(indent), ' ') << "}";
        }
    }

    T_*                           m_Data;
    std::array<std::size_t, DIM_> m_Sizes;
    std::array<int,          DIM_> m_Steps;
};
