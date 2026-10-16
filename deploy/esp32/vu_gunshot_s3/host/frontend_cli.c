// Host build of the firmware frontend for scripts/vu2024_esp/make_golden.py:
// s16 little-endian PCM on stdin -> int8 feature frames ([frame][mel]) on stdout.
#include <stdio.h>

#include "vu_frontend.h"

int main(void)
{
    static vu_frontend_t fe;
    int16_t hop[VU_TINY_HOP_LENGTH];
    int8_t frame[VU_TINY_N_MELS];
    vu_frontend_init(&fe);
    while (fread(hop, sizeof(int16_t), VU_TINY_HOP_LENGTH, stdin) == VU_TINY_HOP_LENGTH) {
        if (vu_frontend_push(&fe, hop, frame)) {
            fwrite(frame, 1, sizeof(frame), stdout);
        }
    }
    return 0;
}
