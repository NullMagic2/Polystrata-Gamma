// Link against the baseline x86-64 libm ABI on build hosts with glibc 2.43.
extern "C" float gamma_sqrtf(float);
asm(".symver gamma_sqrtf,sqrtf@GLIBC_2.2.5");
extern "C" float __wrap_sqrtf(float x) { return gamma_sqrtf(x); }
