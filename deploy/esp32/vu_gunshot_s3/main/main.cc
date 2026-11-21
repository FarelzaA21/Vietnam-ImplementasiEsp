// Vu gunshot detector on the ESP32-S3: streaming log-mel frontend + int8 student (esp-tflite-micro,
// with the ESP-NN SIMD kernels the S3 build picks up automatically).
//
// Boot:  1. load the model and allocate the arena (prints the arena actually used),
//        2. self-test: stream main/golden.bin through frontend + model and compare with Python,
//        3. live: INMP441 on I2S at 16 kHz; a 374 x 32 int8 feature ring holds the last 6 s and
//           the model scores it every CONFIG_VU_INFER_EVERY_FRAMES frames,
//        or 3. PC stream: 6 s windows of PCM from host/stream_dataset.py over the console UART.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "vu_frontend.h"
#include "vu_tiny_model_data.h"

namespace {

const char *TAG = "vu";

constexpr int kFeatureBytes = VU_TINY_NUM_FRAMES * VU_TINY_N_MELS;

// Feature ring: the last NUM_FRAMES frames, written at ring_next (the oldest frame once full).
struct FeatureRing {
    int8_t data[kFeatureBytes];
    int next = 0;
    int count = 0;

    void reset() { next = count = 0; }

    void push(const int8_t *frame)
    {
        memcpy(&data[next * VU_TINY_N_MELS], frame, VU_TINY_N_MELS);
        next = (next + 1) % VU_TINY_NUM_FRAMES;
        if (count < VU_TINY_NUM_FRAMES) {
            ++count;
        }
    }

    bool full() const { return count == VU_TINY_NUM_FRAMES; }

    // Oldest frame first, the [frame][mel] layout the model was trained on.
    void unroll(int8_t *out) const
    {
        const int tail = (VU_TINY_NUM_FRAMES - next) * VU_TINY_N_MELS;
        memcpy(out, &data[next * VU_TINY_N_MELS], tail);
        memcpy(out + tail, data, next * VU_TINY_N_MELS);
    }
};

vu_frontend_t g_frontend;
FeatureRing g_ring;
tflite::MicroInterpreter *g_interpreter = nullptr;

bool setup_model()
{
    const tflite::Model *model = tflite::GetModel(g_vu_tiny_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "model schema %lu, TFLite Micro expects %d", model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    static tflite::MicroMutableOpResolver<7> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddMean();
    resolver.AddPad();
    resolver.AddReduceMax();
    resolver.AddReshape();

    const size_t arena_size = CONFIG_VU_ARENA_KB * 1024;
    uint8_t *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (arena == nullptr) {
        ESP_LOGE(TAG, "no %u B of internal RAM for the arena (largest free block %u B)", arena_size,
                 heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        return false;
    }
    g_interpreter = new tflite::MicroInterpreter(model, resolver, arena, arena_size);
    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed: raise CONFIG_VU_ARENA_KB");
        return false;
    }
    TfLiteTensor *input = g_interpreter->input(0);
    if (input->type != kTfLiteInt8 || input->bytes != kFeatureBytes) {
        ESP_LOGE(TAG, "unexpected input tensor (%u bytes)", input->bytes);
        return false;
    }
    ESP_LOGI(TAG, "model %u B, arena used %u of %u B, free internal heap %u B", g_vu_tiny_model_len,
             g_interpreter->arena_used_bytes(), arena_size, heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    return true;
}

int8_t *model_input() { return g_interpreter->input(0)->data.int8; }

// Runs the model on whatever is in its input tensor; returns the dequantised gunshot logit.
float invoke_model(int64_t *elapsed_us)
{
    const int64_t start = esp_timer_get_time();
    if (g_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke failed");
    }
    *elapsed_us = esp_timer_get_time() - start;
    const int8_t q = g_interpreter->output(0)->data.int8[0];
    return (q - VU_TINY_OUTPUT_ZERO_POINT) * VU_TINY_OUTPUT_SCALE;
}

#if CONFIG_VU_RUN_SELFTEST
extern const uint8_t golden_start[] asm("_binary_golden_bin_start");
extern const uint8_t golden_end[] asm("_binary_golden_bin_end");

uint32_t read_u32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

// Layout written by scripts/vu2024_esp/make_golden.py.
void run_selftest()
{
    const uint8_t *p = golden_start;
    if (golden_end - golden_start < 16 || memcmp(p, "VUG1", 4) != 0) {
        ESP_LOGE(TAG, "golden.bin missing or stale: run scripts/vu2024_esp/make_golden.py");
        return;
    }
    const uint32_t clips = read_u32(p + 4), samples = read_u32(p + 8), features = read_u32(p + 12);
    if (samples != VU_TINY_CONTEXT_SAMPLES || features != kFeatureBytes) {
        ESP_LOGE(TAG, "golden.bin was made for another frontend: rerun make_golden.py");
        return;
    }
    p += 16;
    for (uint32_t c = 0; c < clips; ++c) {
        char name[65] = {};
        memcpy(name, p, 64);
        int32_t label;
        float expected_logit;
        memcpy(&label, p + 64, 4);
        memcpy(&expected_logit, p + 68, 4);
        const uint8_t *pcm = p + 72;
        const int8_t *expected = reinterpret_cast<const int8_t *>(pcm + samples * sizeof(int16_t));
        p = reinterpret_cast<const uint8_t *>(expected) + features;

        vu_frontend_reset(&g_frontend);
        g_ring.reset();
        int16_t hop[VU_TINY_HOP_LENGTH];
        int8_t frame[VU_TINY_N_MELS];
        int64_t frontend_us = 0;
        for (uint32_t s = 0; s + VU_TINY_HOP_LENGTH <= samples; s += VU_TINY_HOP_LENGTH) {
            memcpy(hop, pcm + s * sizeof(int16_t), sizeof(hop));  // flash data may be unaligned
            const int64_t start = esp_timer_get_time();
            if (vu_frontend_push(&g_frontend, hop, frame)) {
                g_ring.push(frame);
            }
            frontend_us += esp_timer_get_time() - start;
            if ((s / VU_TINY_HOP_LENGTH) % 64 == 0) {
                vTaskDelay(1);  // let the idle task feed the watchdog
            }
        }

        int8_t *got = model_input();
        g_ring.unroll(got);
        int differ = 0, max_diff = 0;
        for (int i = 0; i < kFeatureBytes; ++i) {
            const int d = std::abs(got[i] - expected[i]);
            differ += d != 0;
            max_diff = d > max_diff ? d : max_diff;
        }
        int64_t invoke_us;
        const float logit = invoke_model(&invoke_us);
        ESP_LOGI(TAG, "selftest %s (label %ld): frames %d, features differ %d/%d (max %d), "
                      "logit %.3f vs python %.3f -> %s",
                 name, label, g_ring.count, differ, kFeatureBytes, max_diff, logit, expected_logit,
                 logit >= VU_TINY_THRESHOLD_LOGIT ? "GUNSHOT" : "noise");
        ESP_LOGI(TAG, "selftest timing: frontend %.2f ms/frame, model %.1f ms/window",
                 frontend_us / 1000.0 / g_ring.count, invoke_us / 1000.0);
        if (!g_ring.full() || max_diff > 1 || std::fabs(logit - expected_logit) > 2 * VU_TINY_OUTPUT_SCALE) {
            ESP_LOGW(TAG, "selftest MISMATCH on %s", name);
        }
    }
}
#endif  // CONFIG_VU_RUN_SELFTEST

#if CONFIG_VU_LIVE_MIC
SemaphoreHandle_t g_ring_lock;
TaskHandle_t g_infer_task;
volatile float g_level_dbfs = -120.0f;

i2s_chan_handle_t start_i2s()
{
    i2s_chan_handle_t rx;
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 8;
    chan_cfg.dma_frame_num = VU_TINY_HOP_LENGTH;  // 8 x 16 ms of DMA buffering
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, nullptr, &rx));

    // INMP441: 24-bit samples left-justified in 32-bit slots; L/R pin to GND = left slot.
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(VU_TINY_SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = static_cast<gpio_num_t>(CONFIG_VU_I2S_BCLK_GPIO),
            .ws = static_cast<gpio_num_t>(CONFIG_VU_I2S_WS_GPIO),
            .dout = I2S_GPIO_UNUSED,
            .din = static_cast<gpio_num_t>(CONFIG_VU_I2S_DIN_GPIO),
            .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false},
        },
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    return rx;
}

// Highest priority: never lets the DMA overflow while the model runs.
void audio_task(void *)
{
    i2s_chan_handle_t rx = start_i2s();
    static int32_t raw[VU_TINY_HOP_LENGTH];
    int16_t hop[VU_TINY_HOP_LENGTH];
    int8_t frame[VU_TINY_N_MELS];
    double energy = 0.0;
    int frames = 0;
    vu_frontend_reset(&g_frontend);
    while (true) {
        size_t got = 0;
        ESP_ERROR_CHECK(i2s_channel_read(rx, raw, sizeof(raw), &got, portMAX_DELAY));
        if (got != sizeof(raw)) {
            continue;
        }
        for (int i = 0; i < VU_TINY_HOP_LENGTH; ++i) {
            int32_t v = raw[i] >> CONFIG_VU_MIC_SHIFT;
            v = v > INT16_MAX ? INT16_MAX : (v < INT16_MIN ? INT16_MIN : v);
            hop[i] = static_cast<int16_t>(v);
            energy += static_cast<double>(v) * v;
        }
        if (!vu_frontend_push(&g_frontend, hop, frame)) {
            continue;
        }
        xSemaphoreTake(g_ring_lock, portMAX_DELAY);
        g_ring.push(frame);
        const bool full = g_ring.full();
        xSemaphoreGive(g_ring_lock);

        if (++frames % CONFIG_VU_INFER_EVERY_FRAMES == 0) {
            const double rms = std::sqrt(energy / (CONFIG_VU_INFER_EVERY_FRAMES * VU_TINY_HOP_LENGTH)) / 32768.0;
            g_level_dbfs = rms > 0 ? 20.0 * std::log10(rms) : -120.0f;
            energy = 0.0;
            if (full) {
                xTaskNotifyGive(g_infer_task);
            }
        }
    }
}

void infer_task(void *)
{
    if (CONFIG_VU_LED_GPIO >= 0) {
        gpio_reset_pin(static_cast<gpio_num_t>(CONFIG_VU_LED_GPIO));
        gpio_set_direction(static_cast<gpio_num_t>(CONFIG_VU_LED_GPIO), GPIO_MODE_OUTPUT);
    }
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        xSemaphoreTake(g_ring_lock, portMAX_DELAY);
        g_ring.unroll(model_input());  // the audio task keeps filling the ring while the model runs
        xSemaphoreGive(g_ring_lock);
        int64_t invoke_us;
        const float logit = invoke_model(&invoke_us);
        const bool gunshot = logit >= VU_TINY_THRESHOLD_LOGIT;
        printf("t=%.1fs level=%.1f dBFS logit=%.2f p=%.3f model=%.0fms %s\n", esp_timer_get_time() / 1e6,
               g_level_dbfs, logit, 1.0f / (1.0f + expf(-logit)), invoke_us / 1000.0,
               gunshot ? "<<< GUNSHOT" : "");
        if (CONFIG_VU_LED_GPIO >= 0) {
            gpio_set_level(static_cast<gpio_num_t>(CONFIG_VU_LED_GPIO), gunshot);
        }
    }
}
#endif  // CONFIG_VU_LIVE_MIC

#if CONFIG_VU_PC_STREAM
// PC streaming test (host/stream_dataset.py), one 6 s window at a time over the console UART:
//   host "VUW1"                                  -> esp "VUR READY"
//   host kStreamBlockHops hops of s16le PCM      -> esp "VUR ACK"   (until kStreamHops hops)
//                                                   esp "VUR RESULT logit=... p=... gunshot=..."
// The ACK per block is the flow control, so no audio is dropped while the model runs.
constexpr uart_port_t kStreamUart = static_cast<uart_port_t>(CONFIG_ESP_CONSOLE_UART_NUM);
constexpr int kStreamHops = VU_TINY_CONTEXT_SAMPLES / VU_TINY_HOP_LENGTH;
constexpr int kStreamBlockHops = 25;
static_assert(kStreamHops % kStreamBlockHops == 0, "a window must be a whole number of blocks");
constexpr TickType_t kStreamTimeout = pdMS_TO_TICKS(3000);

void stream_wait_magic()
{
    static const char magic[] = "VUW1";
    int matched = 0;
    while (matched < 4) {
        uint8_t c;
        if (uart_read_bytes(kStreamUart, &c, 1, portMAX_DELAY) != 1) {
            continue;
        }
        matched = c == magic[matched] ? matched + 1 : (c == magic[0] ? 1 : 0);
    }
}

void stream_task(void *)
{
    ESP_ERROR_CHECK(uart_driver_install(kStreamUart, 16 * 1024, 0, 0, nullptr, 0));
    static int16_t block[kStreamBlockHops * VU_TINY_HOP_LENGTH];
    int8_t frame[VU_TINY_N_MELS];
    printf("VUR IDLE\n");
    fflush(stdout);
    while (true) {
        stream_wait_magic();
        vu_frontend_reset(&g_frontend);
        g_ring.reset();
        printf("VUR READY\n");
        fflush(stdout);

        int64_t frontend_us = 0;
        bool complete = true;
        for (int b = 0; b < kStreamHops / kStreamBlockHops; ++b) {
            const int got = uart_read_bytes(kStreamUart, block, sizeof(block), kStreamTimeout);
            if (got != static_cast<int>(sizeof(block))) {
                printf("VUR ERROR timeout in block %d (%d of %u bytes)\n", b, got < 0 ? 0 : got, sizeof(block));
                fflush(stdout);
                complete = false;
                break;
            }
            const int64_t start = esp_timer_get_time();
            for (int h = 0; h < kStreamBlockHops; ++h) {
                if (vu_frontend_push(&g_frontend, &block[h * VU_TINY_HOP_LENGTH], frame)) {
                    g_ring.push(frame);
                }
            }
            frontend_us += esp_timer_get_time() - start;
            printf("VUR ACK\n");
            fflush(stdout);
        }
        if (!complete) {
            continue;
        }

        g_ring.unroll(model_input());
        int64_t invoke_us;
        const float logit = invoke_model(&invoke_us);
        printf("VUR RESULT logit=%.4f p=%.4f gunshot=%d frontend_ms=%.3f model_ms=%.1f\n", logit,
               1.0f / (1.0f + expf(-logit)), logit >= VU_TINY_THRESHOLD_LOGIT, frontend_us / 1000.0 / g_ring.count,
               invoke_us / 1000.0);
        fflush(stdout);
    }
}
#endif  // CONFIG_VU_PC_STREAM

}  // namespace

extern "C" void app_main(void)
{
    vu_frontend_init(&g_frontend);
    if (!setup_model()) {
        return;
    }
    ESP_LOGI(TAG, "threshold: logit >= %.3f (picked on valid)", VU_TINY_THRESHOLD_LOGIT);
#if CONFIG_VU_RUN_SELFTEST
    run_selftest();
#endif
#if CONFIG_VU_LIVE_MIC
    g_ring.reset();
    g_ring_lock = xSemaphoreCreateMutex();
    xTaskCreate(infer_task, "vu_infer", 6144, nullptr, 5, &g_infer_task);
    xTaskCreate(audio_task, "vu_audio", 6144, nullptr, 10, nullptr);
    ESP_LOGI(TAG, "listening: I2S BCLK=%d WS=%d SD=%d, scoring the last 6 s every %.2f s", CONFIG_VU_I2S_BCLK_GPIO,
             CONFIG_VU_I2S_WS_GPIO, CONFIG_VU_I2S_DIN_GPIO,
             CONFIG_VU_INFER_EVERY_FRAMES * VU_TINY_HOP_LENGTH / static_cast<float>(VU_TINY_SAMPLE_RATE));
#endif
#if CONFIG_VU_PC_STREAM
    ESP_LOGI(TAG, "PC stream: waiting for host/stream_dataset.py on UART%d", CONFIG_ESP_CONSOLE_UART_NUM);
    xTaskCreate(stream_task, "vu_stream", 6144, nullptr, 5, nullptr);
#endif
}
