/*
 * rqa_dump.h - Single-header C11 / C++20 binary dump helper for agy-vision.
 *
 * Define RQA_DUMP_IMPLEMENTATION in exactly one translation unit before
 * including this header to compile the implementation helpers.
 */

#ifndef RQA_DUMP_H
#define RQA_DUMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RQA_BUF_MAGIC_0 'R'
#define RQA_BUF_MAGIC_1 'Q'
#define RQA_BUF_MAGIC_2 'A'
#define RQA_BUF_MAGIC_3 'B'
#define RQA_BUF_MAGIC_4 'U'
#define RQA_BUF_MAGIC_5 'F'
#define RQA_BUF_MAGIC_6 '0'
#define RQA_BUF_MAGIC_7 '1'

typedef enum RqaPixelFormat {
    RQA_FMT_RGBA8_UNORM = 1,
    RQA_FMT_BGRA8_UNORM = 2,
    RQA_FMT_RGBA16F     = 3,
    RQA_FMT_R32F        = 4,
    RQA_FMT_R16F        = 5,
    RQA_FMT_R8_UNORM    = 6
} RqaPixelFormat;

typedef enum RqaSemantic {
    RQA_SEM_SCENE_RAW    = 1,
    RQA_SEM_DEPTH        = 2,
    RQA_SEM_FOG_TRANS    = 3,
    RQA_SEM_AO_RAW       = 4,
    RQA_SEM_SCENE_POSTFX = 5,
    RQA_SEM_UI_PLANE     = 6,
    RQA_SEM_FINAL        = 7,
    RQA_SEM_NATIVE_1X    = 8
} RqaSemantic;

#define RQA_FLAG_REVERSED_Z          (1u << 0)
#define RQA_FLAG_PREMULTIPLIED_ALPHA (1u << 1)
#define RQA_FLAG_TOP_LEFT_ORIGIN     (1u << 2)
#define RQA_FLAG_SRGB                (1u << 3)

typedef enum RqaResult {
    RQA_OK                 = 0,
    RQA_ERR_INVALID_ARG    = -1,
    RQA_ERR_INVALID_HEADER = -2,
    RQA_ERR_OVERFLOW       = -3,
    RQA_ERR_IO             = -4
} RqaResult;

typedef struct RqaBufHeader {
    uint8_t  magic[8];        /* 0..8   "RQABUF01" */
    uint32_t width;           /* 8..12  */
    uint32_t height;          /* 12..16 */
    uint32_t row_pitch_bytes; /* 16..20 */
    uint16_t pixel_format;    /* 20..22 */
    uint16_t semantic;        /* 22..24 */
    uint32_t frame_index;     /* 24..28 */
    float    scale_factor;    /* 28..32 */
    float    depth_near;      /* 32..36 */
    float    depth_far;       /* 36..40 */
    uint32_t flags;           /* 40..44 */
    uint32_t reserved_pad;    /* 44..48 explicit zero pad for 8-byte alignment */
    uint64_t payload_bytes;   /* 48..56 */
    uint64_t reserved_hash;   /* 56..64 */
} RqaBufHeader;

#if defined(__cplusplus)
static_assert(sizeof(RqaBufHeader) == 64, "RqaBufHeader must be exactly 64 bytes");
static_assert(offsetof(RqaBufHeader, payload_bytes) == 48, "payload_bytes must be at offset 48");
static_assert(offsetof(RqaBufHeader, reserved_hash) == 56, "reserved_hash must be at offset 56");
#else
_Static_assert(sizeof(RqaBufHeader) == 64, "RqaBufHeader must be exactly 64 bytes");
_Static_assert(offsetof(RqaBufHeader, payload_bytes) == 48, "payload_bytes must be at offset 48");
_Static_assert(offsetof(RqaBufHeader, reserved_hash) == 56, "reserved_hash must be at offset 56");
#endif

typedef struct RqaCliOptions {
    const char *state_path;
    const char *qa_dump_dir;
    uint32_t    qa_warmup;
    uint32_t    qa_frames;
    uint32_t    qa_audio_ms;
    bool        qa_headless;
    bool        enabled;
} RqaCliOptions;

static inline uint32_t rqa_pixel_format_bpp(uint16_t pixel_format) {
    switch (pixel_format) {
        case RQA_FMT_RGBA8_UNORM: return 4u;
        case RQA_FMT_BGRA8_UNORM: return 4u;
        case RQA_FMT_RGBA16F:     return 8u;
        case RQA_FMT_R32F:        return 4u;
        case RQA_FMT_R16F:        return 2u;
        case RQA_FMT_R8_UNORM:    return 1u;
        default:                  return 0u;
    }
}

#ifdef RQA_DUMP_IMPLEMENTATION

#ifdef __cplusplus
}
#endif

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline void rqa__put_u16_le(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void rqa__put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void rqa__put_u64_le(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

static inline void rqa__put_f32_le(uint8_t *dst, float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    rqa__put_u32_le(dst, bits);
}

static inline RqaResult rqa_init_header(
    RqaBufHeader *hdr,
    uint32_t width,
    uint32_t height,
    uint32_t row_pitch_bytes,
    uint16_t pixel_format,
    uint16_t semantic,
    uint32_t frame_index,
    float scale_factor,
    float depth_near,
    float depth_far,
    uint32_t flags
) {
    if (hdr == NULL || width == 0u || height == 0u) {
        return RQA_ERR_INVALID_ARG;
    }
    const uint32_t bpp = rqa_pixel_format_bpp(pixel_format);
    if (bpp == 0u || semantic < RQA_SEM_SCENE_RAW || semantic > RQA_SEM_NATIVE_1X) {
        return RQA_ERR_INVALID_HEADER;
    }
    const uint64_t min_pitch = (uint64_t)width * (uint64_t)bpp;
    if (min_pitch > (uint64_t)UINT32_MAX) {
        return RQA_ERR_OVERFLOW;
    }
    uint32_t pitch = row_pitch_bytes;
    if (pitch == 0u) {
        pitch = (uint32_t)min_pitch;
    } else if ((uint64_t)pitch < min_pitch) {
        return RQA_ERR_INVALID_HEADER;
    }
    if ((uint64_t)pitch > UINT64_MAX / (uint64_t)height) {
        return RQA_ERR_OVERFLOW;
    }

    memset(hdr, 0, sizeof(*hdr));
    hdr->magic[0] = (uint8_t)RQA_BUF_MAGIC_0;
    hdr->magic[1] = (uint8_t)RQA_BUF_MAGIC_1;
    hdr->magic[2] = (uint8_t)RQA_BUF_MAGIC_2;
    hdr->magic[3] = (uint8_t)RQA_BUF_MAGIC_3;
    hdr->magic[4] = (uint8_t)RQA_BUF_MAGIC_4;
    hdr->magic[5] = (uint8_t)RQA_BUF_MAGIC_5;
    hdr->magic[6] = (uint8_t)RQA_BUF_MAGIC_6;
    hdr->magic[7] = (uint8_t)RQA_BUF_MAGIC_7;
    hdr->width = width;
    hdr->height = height;
    hdr->row_pitch_bytes = pitch;
    hdr->pixel_format = pixel_format;
    hdr->semantic = semantic;
    hdr->frame_index = frame_index;
    hdr->scale_factor = scale_factor;
    hdr->depth_near = depth_near;
    hdr->depth_far = depth_far;
    hdr->flags = flags;
    hdr->reserved_pad = 0u;
    hdr->payload_bytes = (uint64_t)pitch * (uint64_t)height;
    hdr->reserved_hash = 0u;
    return RQA_OK;
}

static inline RqaResult rqa_validate_header(const RqaBufHeader *hdr) {
    if (hdr == NULL) {
        return RQA_ERR_INVALID_ARG;
    }
    static const uint8_t k_magic[8] = {
        (uint8_t)RQA_BUF_MAGIC_0, (uint8_t)RQA_BUF_MAGIC_1,
        (uint8_t)RQA_BUF_MAGIC_2, (uint8_t)RQA_BUF_MAGIC_3,
        (uint8_t)RQA_BUF_MAGIC_4, (uint8_t)RQA_BUF_MAGIC_5,
        (uint8_t)RQA_BUF_MAGIC_6, (uint8_t)RQA_BUF_MAGIC_7
    };
    if (memcmp(hdr->magic, k_magic, sizeof(k_magic)) != 0) {
        return RQA_ERR_INVALID_HEADER;
    }
    if (hdr->width == 0u || hdr->height == 0u) {
        return RQA_ERR_INVALID_HEADER;
    }
    const uint32_t bpp = rqa_pixel_format_bpp(hdr->pixel_format);
    if (bpp == 0u) {
        return RQA_ERR_INVALID_HEADER;
    }
    if (hdr->semantic < RQA_SEM_SCENE_RAW || hdr->semantic > RQA_SEM_NATIVE_1X) {
        return RQA_ERR_INVALID_HEADER;
    }
    if (hdr->reserved_pad != 0u) {
        return RQA_ERR_INVALID_HEADER;
    }
    const uint64_t min_pitch = (uint64_t)hdr->width * (uint64_t)bpp;
    if ((uint64_t)hdr->row_pitch_bytes < min_pitch) {
        return RQA_ERR_INVALID_HEADER;
    }
    if ((uint64_t)hdr->row_pitch_bytes > UINT64_MAX / (uint64_t)hdr->height) {
        return RQA_ERR_OVERFLOW;
    }
    const uint64_t expected_payload = (uint64_t)hdr->row_pitch_bytes * (uint64_t)hdr->height;
    if (hdr->payload_bytes != expected_payload) {
        return RQA_ERR_INVALID_HEADER;
    }
    return RQA_OK;
}

static inline RqaResult rqa_write_buf_file(
    const char *path,
    const RqaBufHeader *hdr,
    const void *payload,
    size_t payload_size
) {
    if (path == NULL || hdr == NULL || payload == NULL) {
        return RQA_ERR_INVALID_ARG;
    }
    const RqaResult vr = rqa_validate_header(hdr);
    if (vr != RQA_OK) {
        return vr;
    }
    if ((uint64_t)payload_size < hdr->payload_bytes) {
        return RQA_ERR_INVALID_ARG;
    }
    if (hdr->payload_bytes > (uint64_t)SIZE_MAX) {
        return RQA_ERR_OVERFLOW;
    }

    uint8_t raw[64];
    memcpy(raw + 0, hdr->magic, 8u);
    rqa__put_u32_le(raw + 8,  hdr->width);
    rqa__put_u32_le(raw + 12, hdr->height);
    rqa__put_u32_le(raw + 16, hdr->row_pitch_bytes);
    rqa__put_u16_le(raw + 20, hdr->pixel_format);
    rqa__put_u16_le(raw + 22, hdr->semantic);
    rqa__put_u32_le(raw + 24, hdr->frame_index);
    rqa__put_f32_le(raw + 28, hdr->scale_factor);
    rqa__put_f32_le(raw + 32, hdr->depth_near);
    rqa__put_f32_le(raw + 36, hdr->depth_far);
    rqa__put_u32_le(raw + 40, hdr->flags);
    rqa__put_u32_le(raw + 44, hdr->reserved_pad);
    rqa__put_u64_le(raw + 48, hdr->payload_bytes);
    rqa__put_u64_le(raw + 56, hdr->reserved_hash);

    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return RQA_ERR_IO;
    }
    const size_t n_hdr = fwrite(raw, 1u, sizeof(raw), fp);
    const size_t to_write = (size_t)hdr->payload_bytes;
    const size_t n_pay = (n_hdr == sizeof(raw)) ? fwrite(payload, 1u, to_write, fp) : 0u;
    const int close_rc = fclose(fp);
    if (n_hdr != sizeof(raw) || n_pay != to_write || close_rc != 0) {
        return RQA_ERR_IO;
    }
    return RQA_OK;
}

static inline RqaResult rqa_write_wav_f32_stereo(
    const char *path,
    uint32_t sample_rate,
    const float *interleaved_stereo,
    size_t frame_count
) {
    if (path == NULL || sample_rate == 0u || (frame_count > 0u && interleaved_stereo == NULL)) {
        return RQA_ERR_INVALID_ARG;
    }
    const uint16_t channels = 2u;
    const uint16_t bits_per_sample = 32u;
    const uint16_t block_align = (uint16_t)(channels * (bits_per_sample / 8u)); /* 8 */
    if ((uint64_t)sample_rate > (uint64_t)UINT32_MAX / (uint64_t)block_align) {
        return RQA_ERR_OVERFLOW;
    }
    const uint32_t byte_rate = sample_rate * (uint32_t)block_align;

    if ((uint64_t)frame_count > (uint64_t)UINT32_MAX) {
        return RQA_ERR_OVERFLOW;
    }
    const uint64_t data_bytes_64 = (uint64_t)frame_count * (uint64_t)block_align;
    /* RIFF body = "WAVE"(4) + fmt(8+18=26) + fact(8+4=12) + data_hdr(8) + data_bytes */
    const uint64_t riff_size_64 = 4u + 26u + 12u + 8u + data_bytes_64;
    if (data_bytes_64 > (uint64_t)UINT32_MAX || riff_size_64 > (uint64_t)UINT32_MAX) {
        return RQA_ERR_OVERFLOW;
    }

    uint8_t hdr[58];
    /* RIFF header */
    memcpy(hdr + 0,  "RIFF", 4u);
    rqa__put_u32_le(hdr + 4, (uint32_t)riff_size_64);
    memcpy(hdr + 8,  "WAVE", 4u);
    /* fmt chunk (18 bytes: WAVEFORMATEX with cbSize = 0 for WAVE_FORMAT_IEEE_FLOAT = 3) */
    memcpy(hdr + 12, "fmt ", 4u);
    rqa__put_u32_le(hdr + 16, 18u);
    rqa__put_u16_le(hdr + 20, 3u); /* WAVE_FORMAT_IEEE_FLOAT */
    rqa__put_u16_le(hdr + 22, channels);
    rqa__put_u32_le(hdr + 24, sample_rate);
    rqa__put_u32_le(hdr + 28, byte_rate);
    rqa__put_u16_le(hdr + 32, block_align);
    rqa__put_u16_le(hdr + 34, bits_per_sample);
    rqa__put_u16_le(hdr + 36, 0u); /* cbSize */
    /* fact chunk (required for non-PCM IEEE float WAV) */
    memcpy(hdr + 38, "fact", 4u);
    rqa__put_u32_le(hdr + 42, 4u);
    rqa__put_u32_le(hdr + 46, (uint32_t)frame_count);
    /* data chunk header */
    memcpy(hdr + 50, "data", 4u);
    rqa__put_u32_le(hdr + 54, (uint32_t)data_bytes_64);

    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return RQA_ERR_IO;
    }
    if (fwrite(hdr, 1u, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return RQA_ERR_IO;
    }

    /* Stream samples in explicit little-endian IEEE-754 float32 (pre-clamp) */
    uint8_t chunk[2048]; /* 256 stereo frames = 512 floats */
    size_t written_frames = 0u;
    while (written_frames < frame_count) {
        size_t batch = frame_count - written_frames;
        if (batch > 256u) {
            batch = 256u;
        }
        for (size_t i = 0u; i < batch; ++i) {
            const size_t idx = (written_frames + i) * 2u;
            rqa__put_f32_le(chunk + i * 8u,      interleaved_stereo[idx]);
            rqa__put_f32_le(chunk + i * 8u + 4u, interleaved_stereo[idx + 1u]);
        }
        const size_t bytes = batch * 8u;
        if (fwrite(chunk, 1u, bytes, fp) != bytes) {
            fclose(fp);
            return RQA_ERR_IO;
        }
        written_frames += batch;
    }

    if (fclose(fp) != 0) {
        return RQA_ERR_IO;
    }
    return RQA_OK;
}

static inline bool rqa__parse_u32(const char *s, uint32_t *out) {
    if (s == NULL || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || val > (unsigned long long)UINT32_MAX) {
        return false;
    }
    *out = (uint32_t)val;
    return true;
}

static inline const char *rqa__match_opt(
    int argc,
    const char *const *argv,
    int *index,
    const char *name,
    bool *matched
) {
    const char *arg = argv[*index];
    const size_t len = strlen(name);
    if (strcmp(arg, name) == 0) {
        *matched = true;
        if (*index + 1 < argc) {
            *index += 1;
            return argv[*index];
        }
        return NULL;
    }
    if (strncmp(arg, name, len) == 0 && arg[len] == '=') {
        *matched = true;
        return arg + len + 1;
    }
    *matched = false;
    return NULL;
}

static inline RqaResult rqa_parse_cli_options(
    int argc,
    const char *const *argv,
    RqaCliOptions *out
) {
    if (out == NULL || argc < 0 || (argc > 0 && argv == NULL)) {
        return RQA_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->qa_frames = 2u;

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == NULL) {
            continue;
        }
        if (strcmp(argv[i], "--qa-headless") == 0) {
            out->qa_headless = true;
            continue;
        }

        bool matched = false;
        const char *val = NULL;

        val = rqa__match_opt(argc, argv, &i, "--state", &matched);
        if (matched) {
            if (val == NULL || *val == '\0') return RQA_ERR_INVALID_ARG;
            out->state_path = val;
            continue;
        }
        val = rqa__match_opt(argc, argv, &i, "--qa-dump", &matched);
        if (matched) {
            if (val == NULL || *val == '\0') return RQA_ERR_INVALID_ARG;
            out->qa_dump_dir = val;
            out->enabled = true;
            continue;
        }
        val = rqa__match_opt(argc, argv, &i, "--qa-warmup", &matched);
        if (matched) {
            if (!rqa__parse_u32(val, &out->qa_warmup)) return RQA_ERR_INVALID_ARG;
            continue;
        }
        val = rqa__match_opt(argc, argv, &i, "--qa-frames", &matched);
        if (matched) {
            if (!rqa__parse_u32(val, &out->qa_frames)) return RQA_ERR_INVALID_ARG;
            continue;
        }
        val = rqa__match_opt(argc, argv, &i, "--qa-audio-ms", &matched);
        if (matched) {
            if (!rqa__parse_u32(val, &out->qa_audio_ms)) return RQA_ERR_INVALID_ARG;
            continue;
        }
    }
    return RQA_OK;
}

#endif /* RQA_DUMP_IMPLEMENTATION */

#ifdef __cplusplus
}
#endif

#endif /* RQA_DUMP_H */
