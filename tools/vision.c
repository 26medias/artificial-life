// Optional WebAssembly acceleration for the four circular convolutions in
// docs/creature-brain.js. The host applies the nonlinearities in both versions.
// Inputs use [ray, channel]. Weights use [tap, input, output].
typedef float four __attribute__((vector_size(16)));

static float image[64 * 32] __attribute__((aligned(16)));
static four kernel[5 * 32 * 8];
static four offset[8];
static four result[64 * 8];

#define API(name) __attribute__((export_name(#name))) int name(void)
API(input) { return (int) image; }
API(output) { return (int) result; }
API(weights) { return (int) kernel; }
API(bias) { return (int) offset; }

static inline __attribute__((always_inline))
void run(int in, int groups, int stride) {
    for (int r = 0; r < 64; ++r) {
        four a[8];
        for (int k = 0; k < groups; ++k) a[k] = offset[k];
        const four *w = kernel;
        for (int t = -2; t <= 2; ++t) {
            const float *x = image + ((r + 64 + t * stride) & 63) * in;
            for (int i = 0; i < in; ++i) {
                float u = x[i];
                for (int k = 0; k < groups; ++k) a[k] += u * w[k];
                w += groups;
            }
        }
        for (int k = 0; k < groups; ++k) result[r * groups + k] = a[k];
    }
}

__attribute__((export_name("convolve"))) void convolve(int layer) {
    switch (layer) {
        case 0: run(28, 8, 1); break;
        case 2: run(32, 8, 1); break;
        case 4: run(32, 8, 2); break;
        case 6: run(32, 4, 3); break;
    }
}
