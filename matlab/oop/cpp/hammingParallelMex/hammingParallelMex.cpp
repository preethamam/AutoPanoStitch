// Two nearest neighbors of binary descriptors, with several threads
// Compile: "buildtool mex" in matlab/oop, see docs/matlab.md

#include "mex.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

static inline unsigned count_bits(uint64_t x){
#ifdef _MSC_VER
    return (unsigned)__popcnt64(x);
#else
    return (unsigned)__builtin_popcountll(x);
#endif
}

// The descriptors one after the other, 8 bytes per number, the last one filled up with zeros
static std::vector<uint64_t> pack_rows(const uint8_t* bytes, mwSize rows, mwSize nb, mwSize words){
    std::vector<uint64_t> packed(rows * words, 0);
    uint8_t* out = (uint8_t*)packed.data();
    for (mwSize b = 0; b < nb; ++b)
        for (mwSize i = 0; i < rows; ++i) out[i*words*8 + b] = bytes[i + b*rows];
    return packed;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]){
    if (nrhs!=2) mexErrMsgIdAndTxt("hamm2nn:nrhs","Need Abytes,Bbytes");
    const mxArray* A = prhs[0];
    const mxArray* B = prhs[1];
    if (!mxIsUint8(A) || !mxIsUint8(B)) mexErrMsgIdAndTxt("hamm2nn:type","Inputs must be uint8.");
    if (mxGetNumberOfDimensions(A)!=2 || mxGetNumberOfDimensions(B)!=2) mexErrMsgIdAndTxt("hamm2nn:dim","2D only.");

    const mwSize* sa = mxGetDimensions(A);
    const mwSize* sb = mxGetDimensions(B);
    const mwSize N1mw = sa[0];
    const mwSize nb   = sa[1];
    const mwSize N2mw = sb[0];
    if (sb[1] != nb) mexErrMsgIdAndTxt("hamm2nn:cols","Byte width mismatch.");

    const int N1 = (int)N1mw;
    const int N2 = (int)N2mw;

    const uint8_t* Ap = (const uint8_t*)mxGetData(A);  // N1 x nb (col-major)
    const uint8_t* Bp = (const uint8_t*)mxGetData(B);  // N2 x nb (col-major)

    plhs[0] = mxCreateNumericMatrix(N1mw,1,mxUINT32_CLASS,mxREAL);
    plhs[1] = mxCreateNumericMatrix(N1mw,1,mxSINGLE_CLASS,mxREAL);
    plhs[2] = mxCreateNumericMatrix(N1mw,1,mxSINGLE_CLASS,mxREAL);
    uint32_t* idx2 = (uint32_t*)mxGetData(plhs[0]);
    float*    d1   = (float*)mxGetData(plhs[1]);
    float*    d2   = (float*)mxGetData(plhs[2]);

    if (N2==0){
        for (int i=0;i<N1;++i){ idx2[i]=0; d1[i]=mxGetNaN(); d2[i]=mxGetNaN(); }
        return;
    }

    const mwSize words = (nb + 7) / 8;
    const std::vector<uint64_t> Aw = pack_rows(Ap, N1mw, nb, words);
    const std::vector<uint64_t> Bw = pack_rows(Bp, N2mw, nb, words);

    // Neighbors of the rows first to last - 1 of A. No MATLAB functions in here:
    // they must not be called from other threads
    const auto search = [=, &Aw, &Bw](int first, int last) {
        for (int i = first; i < last; ++i) {
            const uint64_t* a = Aw.data() + (mwSize)i * words;
            const uint64_t* b = Bw.data();
            uint16_t best = 0xFFFF, second = 0xFFFF;
            int ibest = -1, isecond = -1;

            for (int j = 0; j < N2; ++j, b += words) {
                unsigned sum = 0;
                for (mwSize w = 0; w < words; ++w) sum += count_bits(a[w] ^ b[w]);
                const uint16_t h = (uint16_t)sum;

                if (h < best) {
                    second = best;  isecond = ibest;
                    best   = h;     ibest   = j;
                } else if ((h <= second) && (j != ibest)) {
                    second = h;     isecond = j;
                }
            }

            if (N2 == 1 || isecond < 0) {
                second = (uint16_t)(nb * 8);
                isecond = ibest;
            }

            idx2[i] = (uint32_t)(ibest + 1);
            d1[i]   = (float)best;
            d2[i]   = (float)second;
        }
    };

    // Starting a thread takes about a millisecond: at least 100 million bytes for each
    const double work = (double)N1 * (double)N2 * (double)nb;
    const int cores = std::max(1, (int)std::thread::hardware_concurrency());
    const int count = std::max(1, (int)std::min({(double)cores, (double)N1, work / 1e8}));
    const auto start = [&](int t) { return (int)((int64_t)N1 * t / count); };

    std::vector<std::thread> threads;
    threads.reserve((size_t)count);
    int started = 1; // this thread does the first part
    try {
        for (; started < count; ++started) threads.emplace_back(search, start(started), start(started + 1));
    } catch (const std::system_error&) {
        // No more threads available: this one does the rest
    }
    search(0, start(1));
    if (started < count) search(start(started), N1);
    for (std::thread& thread : threads) thread.join();
}
