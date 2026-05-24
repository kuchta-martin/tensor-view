#pragma once

#include <cstddef>
#include <stdexcept>

// ── CRange — forward index range [from, to] ──────────────────────────────────

struct CRange {
    CRange(std::size_t from, std::size_t to) : m_From(from), m_To(to) {
        if (from > to)
            throw std::invalid_argument("invalid range");
    }
    std::size_t m_From;
    std::size_t m_To;
};

// ── CRangeRev — reverse index range [from, to] (from >= to) ──────────────────

struct CRangeRev {
    CRangeRev(std::size_t from, std::size_t to) : m_From(from), m_To(to) {
        if (from < to)
            throw std::invalid_argument("invalid range");
    }
    std::size_t m_From;
    std::size_t m_To;
};
