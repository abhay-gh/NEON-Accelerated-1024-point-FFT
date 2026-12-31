#include <stdio.h>
#include <complex.h>
#include <stdlib.h>
#include "platform.h"
#include "xil_printf.h"
#include "xil_cache.h"
#include <xtime_l.h>
#include "xparameters.h"
#include "xaxidma.h"
#include "dma_init.h"
#include "math.h"
#include "NE10.h"
#include "fftw3.h"
#include <sys/time.h>

// Bare-metal syscall stub required by FFTW3's internal timer
int _gettimeofday(struct timeval *tv, void *tzvp) {
    if (tv != NULL) {
        XTime t;
        XTime_GetTime(&t);
        uint64_t total_us = t / (COUNTS_PER_SECOND / 1000000);
        tv->tv_sec  = total_us / 1000000;
        tv->tv_usec = total_us % 1000000;
    }
    return 0;
}

#define N 1024
#define LOG2_N 10

// 1. Bit-Reversal for 1024-point Naive PS FFT
void bitreverse(const float complex dataIn[N], float complex dataOut[N]) {
    for (int i = 0; i < N; i++) {
        int rev = 0, temp = i;
        for (int b = 0; b < LOG2_N; b++) {
            rev = (rev << 1) | (temp & 1);
            temp >>= 1;
        }
        dataOut[i] = dataIn[rev];
    }
}

// 2. 10-Stage Butterfly FFT for 1024-point Naive PS FFT
void FFT_stages(float complex FFT_input[N], float complex FFT_output[N]) {
    for (int i = 0; i < N; i++) {
        FFT_output[i] = FFT_input[i];
    }

    for (int stage = 1; stage <= LOG2_N; stage++) {
        int m = 1 << stage;
        int half_m = m >> 1;
        float theta = -2.0f * M_PI / m;
        float complex wm = cosf(theta) + sinf(theta) * I;

        for (int k = 0; k < N; k += m) {
            float complex w = 1.0f + 0.0f * I;
            for (int j = 0; j < half_m; j++) {
                float complex t = w * FFT_output[k + j + half_m];
                float complex u = FFT_output[k + j];
                FFT_output[k + j]          = u + t;
                FFT_output[k + j + half_m] = u - t;
                w *= wm;
            }
        }
    }
}

int main()
{
    init_platform();

    XTime PS_start_time, PS_end_time;
    XTime NE10_start_time, NE10_end_time;
    XTime FFTW_start_time, FFTW_end_time;
    XTime PL_start_time, PL_end_time;

    static float complex FFT_input[N]       __attribute__((aligned(64)));
    static float complex FFT_output_sw[N]   __attribute__((aligned(64)));
    static float complex FFT_output_hw[N]   __attribute__((aligned(64)));
    static float complex FFT_rev_sw[N]      __attribute__((aligned(64)));
    static ne10_fft_cpx_float32_t ne10_in[N], ne10_out[N];
    static fftwf_complex fftw_in[N]         __attribute__((aligned(64)));
    static fftwf_complex fftw_out[N]        __attribute__((aligned(64)));

    // Non-periodic test signal across N=1024
    for (int i = 0; i < N; i++) {
        FFT_input[i] = (float)(i + 1) * 0.01f + (float)((i * i) % 97) * 0.01f * I;
    }

    ///////////// 1. Naive Software 1024-point FFT (PS)
    XTime_SetTime(0);
    XTime_GetTime(&PS_start_time);
    bitreverse(FFT_input, FFT_rev_sw);
    FFT_stages(FFT_rev_sw, FFT_output_sw);
    XTime_GetTime(&PS_end_time);

    ///////////// 2. Ne10 NEON 1024-point FFT (PS + NEON)
    ne10_init_dsp(1);
    ne10_fft_cfg_float32_t cfg = ne10_fft_alloc_c2c_float32_neon(N);
    for (int i = 0; i < N; i++) {
        ne10_in[i].r = crealf(FFT_input[i]);
        ne10_in[i].i = cimagf(FFT_input[i]);
    }

    XTime_SetTime(0);
    XTime_GetTime(&NE10_start_time);
    ne10_fft_c2c_1d_float32_neon(ne10_out, ne10_in, cfg, 0);
    XTime_GetTime(&NE10_end_time);

    ///////////// 3. FFTW3 NEON 1024-point FFT (PS + NEON)
    fftwf_plan plan = fftwf_plan_dft_1d(N, fftw_in, fftw_out, FFTW_FORWARD, FFTW_ESTIMATE);
    if (plan == NULL) {
        printf("\n\rFFTW Plan creation failed! Increase Heap Size in lscript.ld.\n\r");
        return 1;
    }
    for (int i = 0; i < N; i++) {
        fftw_in[i] = FFT_input[i];
    }

    XTime_SetTime(0);
    XTime_GetTime(&FFTW_start_time);
    fftwf_execute(plan);
    XTime_GetTime(&FFTW_end_time);

    ///////////// 4. Hardware 1024-point FFT (PL via AXI DMA)
    XAxiDma AxiDMA;
    if (DMA_Init(&AxiDMA, XPAR_AXI_DMA_0_DEVICE_ID) != XST_SUCCESS) {
        return 1;
    }

    XAxiDma_Reset(&AxiDMA);
    while (!XAxiDma_ResetIsDone(&AxiDMA));

    Xil_DCacheFlushRange((UINTPTR)FFT_input, sizeof(float complex) * N);
    Xil_DCacheInvalidateRange((UINTPTR)FFT_output_hw, sizeof(float complex) * N);

    XTime_SetTime(0);
    XTime_GetTime(&PL_start_time);

    XAxiDma_SimpleTransfer(&AxiDMA, (UINTPTR)FFT_output_hw, sizeof(float complex) * N, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_SimpleTransfer(&AxiDMA, (UINTPTR)FFT_input,     sizeof(float complex) * N, XAXIDMA_DMA_TO_DEVICE);

    int timeout = 10000000;
    while ((XAxiDma_Busy(&AxiDMA, XAXIDMA_DMA_TO_DEVICE) || XAxiDma_Busy(&AxiDMA, XAXIDMA_DEVICE_TO_DMA)) && --timeout > 0);

    XTime_GetTime(&PL_end_time);

    if (timeout == 0) {
        printf("\n\rDMA Timeout! MM2S_SR=0x%08lx, S2MM_SR=0x%08lx\n\r",
               XAxiDma_ReadReg(AxiDMA.RegBase, XAXIDMA_TX_OFFSET + XAXIDMA_SR_OFFSET),
               XAxiDma_ReadReg(AxiDMA.RegBase, XAXIDMA_RX_OFFSET + XAXIDMA_SR_OFFSET));
        return 1;
    }

    Xil_DCacheInvalidateRange((UINTPTR)FFT_output_hw, sizeof(float complex) * N);

    ///////////// Verifying Outputs (First 8 samples + Total Mismatch Check)
    int mismatches = 0;
    for (int i = 0; i < N; i++) {
        if (i < 8) {
            printf("\n\rIdx %d | PS: %.2f%+.2fI | Ne10: %.2f%+.2fI | FFTW: %.2f%+.2fI | PL: %.2f%+.2fI",
                   i,
                   crealf(FFT_output_sw[i]), cimagf(FFT_output_sw[i]),
                   ne10_out[i].r, ne10_out[i].i,
                   crealf(fftw_out[i]), cimagf(fftw_out[i]),
                   crealf(FFT_output_hw[i]), cimagf(FFT_output_hw[i]));
        }
        float diff_ne10 = fabsf(crealf(FFT_output_sw[i]) - ne10_out[i].r) + fabsf(cimagf(FFT_output_sw[i]) - ne10_out[i].i);
        float diff_fftw = fabsf(crealf(FFT_output_sw[i]) - crealf(fftw_out[i])) + fabsf(cimagf(FFT_output_sw[i]) - cimagf(fftw_out[i]));
        float diff_pl   = fabsf(crealf(FFT_output_sw[i]) - crealf(FFT_output_hw[i])) + fabsf(cimagf(FFT_output_sw[i]) - cimagf(FFT_output_hw[i]));
        if (diff_ne10 >= 0.05f || diff_fftw >= 0.05f || diff_pl >= 0.05f) {
            mismatches++;
        }
    }
    printf("\n\rVerification across %d points: %d mismatches found.", N, mismatches);

    ///////////// Execution Time Comparison
    printf("\n\r------- Execution Time Comparison (N=%d) --------", N);
    float time_ps   = 1.0f * (PS_end_time   - PS_start_time)   / (COUNTS_PER_SECOND / 1000000);
    float time_ne10 = 1.0f * (NE10_end_time - NE10_start_time) / (COUNTS_PER_SECOND / 1000000);
    float time_fftw = 1.0f * (FFTW_end_time - FFTW_start_time) / (COUNTS_PER_SECOND / 1000000);
    float time_pl   = 1.0f * (PL_end_time   - PL_start_time)   / (COUNTS_PER_SECOND / 1000000);

    printf("\n\rExecution time for PS (Naive C)  in Micro-seconds: %f", time_ps);
    printf("\n\rExecution time for Ne10 (NEON)   in Micro-seconds: %f", time_ne10);
    printf("\n\rExecution time for FFTW3 (NEON)  in Micro-seconds: %f", time_fftw);
    printf("\n\rExecution time for PL (AXI DMA)  in Micro-seconds: %f\n\r", time_pl);

    fftwf_destroy_plan(plan);
    fftwf_cleanup();
    ne10_fft_destroy_c2c_float32(cfg);
    cleanup_platform();
    return 0;
}
