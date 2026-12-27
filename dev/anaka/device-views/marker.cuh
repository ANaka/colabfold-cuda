#pragma once
#if defined(SP_LIST)
#define TOY_CONTEXT 17u
#else
#define TOY_CONTEXT 11u
#endif

#if __has_include(<toy_optional_q73.cuh>)
#include <toy_optional_q73.cuh>
#else
#define TOY_NESTED 13u
#endif
