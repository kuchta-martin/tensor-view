#include "tensor.hpp"

#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

template <typename T_>
static std::string toString(const T_& x) {
    std::ostringstream oss;
    oss << x;
    return oss.str();
}

int main() {
    CTensor<int, 2> m1(0, 3, 5);
    CTensor<int, 2> m2{{1, 2, 3}, {4, 5, 6}};
    CTensor<int, 3> m3{
        {
            {10, 11, 12, 13, 14},
            {15, 16, 17, 18, 19},
            {20, 21, 22, 23, 24},
            {25, 26, 27, 28, 29},
        },
        {
            {31, 32, 33, 34, 35},
            {36, 37, 38, 39, 40},
            {41, 42, 43, 44, 45},
            {46, 47, 48, 49, 50},
        },
        {
            {60, 61, 62, 63, 64},
            {65, 66, 67, 68, 69},
            {70, 71, 72, 73, 74},
            {75, 76, 77, 78, 79},
        }};
    CTensor<std::string, 2> m4{{"test", "progtest"}, {"PA1", "PA2"}};

    assert(toString(m1) == "{\n  {0, 0, 0, 0, 0},\n  {0, 0, 0, 0, 0},\n  {0, 0, 0, 0, 0}\n}");
    assert(toString(m2) == "{\n  {1, 2, 3},\n  {4, 5, 6}\n}");
    assert(toString(m4) == "{\n  {test, progtest},\n  {PA1, PA2}\n}");

    assert(toString(m2.slice(CRange(0, 1), CRange(1, 2))) == "{\n  {2, 3},\n  {5, 6}\n}");
    assert(toString(m2.slice(0, CRange(1, 2))) == "{2, 3}");
    assert(toString(m2.slice(1)) == "{4, 5, 6}");
    assert(toString(m2.slice(CRange(0, 1), 2)) == "{3, 6}");

    auto v3 = m3.slice(CRange(1, 2), CRange(0, 2), CRange(0, 3));
    assert(toString(v3) == "{\n  {\n    {31, 32, 33, 34},\n    {36, 37, 38, 39},\n    {41, 42, 43, 44}\n  },\n  {\n    {60, 61, 62, 63},\n    {65, 66, 67, 68},\n    {70, 71, 72, 73}\n  }\n}");

    auto v2 = m3.slice(CRangeRev(2, 0), 2);
    assert(toString(v2) == "{\n  {70, 71, 72, 73, 74},\n  {41, 42, 43, 44, 45},\n  {20, 21, 22, 23, 24}\n}");

    assert(v2(1, 1) == 42);
    v2(1, 1) = 666;
    assert(v2(1, 1) == 666);
    assert(m3(1, 2, 1) == 666);   // view writes through to the tensor

    try { m3(2, 3, 5)++; assert(false); } catch (const std::exception&) {}
    try { v2(2, 5)--;   assert(false); } catch (const std::exception&) {}
    try {
        CTensor<int, 2> bad{{3, 5, 8}, {2, 7}};
        assert(false);
    } catch (const std::exception&) {}
    try { m1.slice(CRange(0, 4), CRange(0, 2)); assert(false); } catch (const std::exception&) {}

    std::cout << "All assertions passed.\n\n";

    std::cout << "m2:\n" << m2 << "\n\n";
    std::cout << "m3 slice CRange(1,2) x CRange(0,2) x CRange(0,3):\n" << v3 << "\n\n";
    std::cout << "m4 reverse slice:\n"
              << m4.slice(CRangeRev(1, 0), CRangeRev(1, 0)) << "\n";

    return 0;
}
