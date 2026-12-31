#include <stdio.h>
#include <complex.h>
#include <stdlib.h>
#include <sys/time.h>
#include "xil_printf.h"
#include "xil_cache.h"
#include <xtime_l.h>
#include "xparameters.h"
#include "xaxidma.h"
#include "dma_init.h"
#include "math.h"
#include "NE10.h"
#include "fftw3.h"

/* FreeRTOS includes */
#include "FreeRTOS.h"
#include "task.h"
#include "semphr.h"

#define N 1024
#define LOG2_N 10

static SemaphoreHandle_t xPrintMutex;

// Bare-metal/FreeRTOS syscall stub required by FFTW3's internal timer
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

// High-Priority Task: Real-time heartbeat running strictly every 500 ms
static void heartbeat_task(void *pvParameters)
{
    TickType_t xLastWakeTime = xTaskGetTickCount();
    const TickType_t xPeriod = pdMS_TO_TICKS(500);
    int beat = 0;

    for (;;) {
        beat++;
        if (xSemaphoreTake(xPrintMutex, portMAX_DELAY) == pdTRUE) {
            printf("[HEARTBEAT | Prio 2] Beat #%d at %lu ms\n\r",
                   beat,
                   (unsigned long)(xTaskGetTickCount() * portTICK_PERIOD_MS));
            xSemaphoreGive(xPrintMutex);
        }
        vTaskDelayUntil(&xLastWakeTime, xPeriod);
    }
}

// Lower-Priority Task: Runs the 4-way FFT benchmark every 1000 ms
static void fft_benchmark_task(void *pvParameters)
{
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

    // One-time setup
    for (int i = 0; i < N; i++) {
        FFT_input[i] = (float)(i + 1) * 0.01f + (float)((i * i) % 97) * 0.01f * I;
    }

    ne10_init_dsp(1);
    ne10_fft_cfg_float32_t cfg = ne10_fft_alloc_c2c_float32_neon(N);
    for (int i = 0; i < N; i++) {
        ne10_in[i].r = crealf(FFT_input[i]);
        ne10_in[i].i = cimagf(FFT_input[i]);
    }

    fftwf_plan plan = fftwf_plan_dft_1d(N, fftw_in, fftw_out, FFTW_FORWARD, FFTW_ESTIMATE);
    if (plan == NULL) {
        xil_printf("FFTW Plan creation failed!\n\r");
        vTaskDelete(NULL);
    }
    for (int i = 0; i < N; i++) {
        fftw_in[i] = FFT_input[i];
    }

    XAxiDma AxiDMA;
    if (DMA_Init(&AxiDMA, XPAR_AXI_DMA_0_DEVICE_ID) != XST_SUCCESS) {
        vTaskDelete(NULL);
    }

    int run = 0;
    for (;;) {
        run++;

        // 1. Naive PS
        XTime_GetTime(&PS_start_time);
        bitreverse(FFT_input, FFT_rev_sw);
        FFT_stages(FFT_rev_sw, FFT_output_sw);
        XTime_GetTime(&PS_end_time);

        // 2. Ne10 NEON
        XTime_GetTime(&NE10_start_time);
        ne10_fft_c2c_1d_float32_neon(ne10_out, ne10_in, cfg, 0);
        XTime_GetTime(&NE10_end_time);

        // 3. FFTW3 NEON
        XTime_GetTime(&FFTW_start_time);
        fftwf_execute(plan);
        XTime_GetTime(&FFTW_end_time);

        // 4. PL via AXI DMA
        XAxiDma_Reset(&AxiDMA);
        while (!XAxiDma_ResetIsDone(&AxiDMA));

        Xil_DCacheFlushRange((UINTPTR)FFT_input, sizeof(float complex) * N);
        Xil_DCacheInvalidateRange((UINTPTR)FFT_output_hw, sizeof(float complex) * N);

        XTime_GetTime(&PL_start_time);
        XAxiDma_SimpleTransfer(&AxiDMA, (UINTPTR)FFT_output_hw, sizeof(float complex) * N, XAXIDMA_DEVICE_TO_DMA);
        XAxiDma_SimpleTransfer(&AxiDMA, (UINTPTR)FFT_input,     sizeof(float complex) * N, XAXIDMA_DMA_TO_DEVICE);

        int timeout = 10000000;
        while ((XAxiDma_Busy(&AxiDMA, XAXIDMA_DMA_TO_DEVICE) || XAxiDma_Busy(&AxiDMA, XAXIDMA_DEVICE_TO_DMA)) && --timeout > 0);
        XTime_GetTime(&PL_end_time);

        Xil_DCacheInvalidateRange((UINTPTR)FFT_output_hw, sizeof(float complex) * N);

        // Print results safely using Mutex
        if (xSemaphoreTake(xPrintMutex, portMAX_DELAY) == pdTRUE) {
            float time_ps   = 1.0f * (PS_end_time   - PS_start_time)   / (COUNTS_PER_SECOND / 1000000);
            float time_ne10 = 1.0f * (NE10_end_time - NE10_start_time) / (COUNTS_PER_SECOND / 1000000);
            float time_fftw = 1.0f * (FFTW_end_time - FFTW_start_time) / (COUNTS_PER_SECOND / 1000000);
            float time_pl   = 1.0f * (PL_end_time   - PL_start_time)   / (COUNTS_PER_SECOND / 1000000);

            printf("[FFT TASK  | Prio 1] Run #%d (at %lu ms) -> PS: %.1f us | Ne10: %.1f us | FFTW: %.1f us | PL: %.1f us\n\r",
                   run,
                   (unsigned long)(xTaskGetTickCount() * portTICK_PERIOD_MS),
                   time_ps, time_ne10, time_fftw, time_pl);
            xSemaphoreGive(xPrintMutex);
        }

        // Yield CPU for 1000 ms (lets lower/equal priority tasks run too)
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

int main(void)
{
    xPrintMutex = xSemaphoreCreateMutex();

    // Higher priority: strict 500 ms heartbeat
    xTaskCreate(heartbeat_task,
                "Heartbeat",
                1024,
                NULL,
                tskIDLE_PRIORITY + 2,
                NULL);

    // Lower priority: 4-way FFT benchmark every 1000 ms
    xTaskCreate(fft_benchmark_task,
                "FFT_Task",
                4096,
                NULL,
                tskIDLE_PRIORITY + 1,
                NULL);

    vTaskStartScheduler();

    for (;;);
    return 0;
}
