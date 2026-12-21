use av_format::{
    DumpManifest, FLAG_SRGB, FLAG_TOP_LEFT_ORIGIN, FormatError, MmapRqaBuffer, RqaBufHeader,
    RqaPixelFormat, RqaSemantic, f16_bits_to_srgb_u8, f32_linear_to_srgb_u8, hash_file_blake3,
    linear_to_srgb, resolve_binary_blake3, srgb_to_linear, write_rqabuf, write_rqabuf_r8,
    write_rqabuf_r16f, write_rqabuf_r32f, write_rqabuf_rgba8, write_rqabuf_rgba16f,
};
use half::f16;
use std::path::PathBuf;
use std::process::Command;
use tempfile::tempdir;

#[test]
fn header_layout_and_validation() {
    assert_eq!(std::mem::size_of::<RqaBufHeader>(), 64);
    assert_eq!(std::mem::offset_of!(RqaBufHeader, payload_bytes), 48);
    assert_eq!(std::mem::offset_of!(RqaBufHeader, reserved_hash), 56);

    let mut hdr = RqaBufHeader::new(
        16,
        8,
        0,
        RqaPixelFormat::Rgba16f,
        RqaSemantic::Final,
        0,
        1.0,
        0.1,
        1000.0,
        FLAG_TOP_LEFT_ORIGIN,
    )
    .unwrap();
    assert_eq!(hdr.row_pitch_bytes, 16 * 8);
    assert_eq!(hdr.payload_bytes, 16 * 8 * 8);
    hdr.validate().unwrap();

    // Non-zero reserved_pad must fail validation
    hdr.reserved_pad = 1;
    assert!(hdr.validate().is_err());
}

#[test]
fn unaligned_pitch_f16_and_bottom_left_flip() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("f16_unaligned.rqabuf");

    // 4x2 RGBA16F with unaligned row_pitch_bytes = 4 * 8 + 3 = 35 bytes!
    // Omit FLAG_TOP_LEFT_ORIGIN to exercise automatic bottom-left Y-flip.
    let mut pixels = vec![[0.0f32; 4]; 8];
    // Physical row 0 (bottom) -> logical row 1
    pixels[0] = [0.25, 0.5, 0.75, 1.0];
    // Physical row 1 (top) -> logical row 0
    pixels[4] = [1.0, 0.125, 0.0, 0.5];

    write_rqabuf_rgba16f(
        &path,
        4,
        2,
        35,
        RqaSemantic::ScenePostFx,
        0,
        0, // bottom-left origin
        &pixels,
    )
    .unwrap();

    let buf = MmapRqaBuffer::open(&path).unwrap();
    let top_left = buf.read_rgba_f32(0, 0);
    let bottom_left = buf.read_rgba_f32(0, 1);

    assert!((top_left[0] - 1.0).abs() < 1e-3);
    assert!((top_left[1] - 0.125).abs() < 1e-3);
    assert!((top_left[3] - 0.5).abs() < 1e-3);

    assert!((bottom_left[0] - 0.25).abs() < 1e-3);
    assert!((bottom_left[1] - 0.5).abs() < 1e-3);
    assert!((bottom_left[2] - 0.75).abs() < 1e-3);
}

#[test]
fn srgb_iec_roundtrip() {
    for i in 0..=255 {
        let s = i as f32 / 255.0;
        let lin = srgb_to_linear(s);
        let back = linear_to_srgb(lin);
        assert!((s - back).abs() < 1e-5, "failed at i={i}: {s} vs {back}");
    }
}

#[test]
fn manifest_accepts_map_and_list_and_prevents_hash_spoofing() {
    let dir = tempdir().unwrap();
    let bin_path = dir.path().join("game.exe");
    std::fs::write(&bin_path, b"real game binary v1").unwrap();
    let real_hash = hash_file_blake3(&bin_path).unwrap();

    let spoofed_hash = "a".repeat(64);
    assert_ne!(real_hash, spoofed_hash);

    // Must return the real disk hash when binary exists on disk
    let resolved = resolve_binary_blake3(Some(&bin_path), Some(&spoofed_hash)).unwrap();
    assert_eq!(resolved, real_hash);

    // Map-style buffers
    let m_map = dir.path().join("manifest_map.json");
    std::fs::write(
        &m_map,
        format!(
            r#"{{
                "schema_version": 1,
                "project_id": "test_proj",
                "binary_path": "game.exe",
                "binary_blake3": "{spoofed_hash}",
                "scene_id": "scene_map",
                "scene_static": true,
                "backend": "vulkan",
                "frame_graph_order": ["scene", "bloom", "ui_composite"],
                "frames": [{{
                    "frame_index": 0,
                    "buffers": {{ "final": "f0_final.rqabuf", "ui_plane": "f0_ui.rqabuf" }}
                }}]
            }}"#
        ),
    )
    .unwrap();
    let parsed_map = DumpManifest::from_file(&m_map).unwrap();
    assert_eq!(
        parsed_map.frames[0]
            .buffers
            .resolve_semantic(RqaSemantic::Final, dir.path()),
        Some(dir.path().join("f0_final.rqabuf"))
    );

    // List-style buffers
    let m_list = dir.path().join("manifest_list.json");
    std::fs::write(
        &m_list,
        r#"{
            "schema_version": 1,
            "project_id": "test_proj",
            "scene_id": "scene_list",
            "frames": [{
                "frame_index": 0,
                "buffers": [
                    { "semantic": "Final", "path": "f0_final.rqabuf" },
                    { "semantic": "ao_raw", "path": "f0_ao.rqabuf" }
                ]
            }]
        }"#,
    )
    .unwrap();
    let parsed_list = DumpManifest::from_file(&m_list).unwrap();
    assert_eq!(
        parsed_list.frames[0]
            .buffers
            .resolve_semantic(RqaSemantic::AoRaw, dir.path()),
        Some(dir.path().join("f0_ao.rqabuf"))
    );

    // Quick RGBA8 roundtrip
    let p_rgba = dir.path().join("rgba.rqabuf");
    write_rqabuf_rgba8(
        &p_rgba,
        2,
        2,
        0,
        RqaSemantic::Final,
        0,
        FLAG_TOP_LEFT_ORIGIN | FLAG_SRGB,
        &[[255, 0, 128, 255]; 4],
    )
    .unwrap();
    let rb = MmapRqaBuffer::open(&p_rgba).unwrap();
    assert_eq!(rb.read_rgba_srgb_u8(1, 1), [255, 0, 128, 255]);
}

fn find_compiler(candidates: &[&str]) -> Option<String> {
    for c in candidates {
        if Command::new(c)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some((*c).to_string());
        }
    }
    None
}

#[test]
fn c11_and_cpp20_rqa_dump_header_compile_and_interop() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("../..").join("include");
    assert!(
        include_dir.join("rqa_dump.h").is_file(),
        "include/rqa_dump.h must exist"
    );

    let dir = tempdir().unwrap();
    let c_src = dir.path().join("test_rqa.c");
    let cpp_src = dir.path().join("test_rqa.cpp");
    let c_exe = dir.path().join("test_rqa_c.exe");
    let cpp_exe = dir.path().join("test_rqa_cpp.exe");
    let out_buf = dir.path().join("from_c.rqabuf");
    let out_wav = dir.path().join("from_c.wav");

    let shared_source = r#"
#define RQA_DUMP_IMPLEMENTATION
#include "rqa_dump.h"

int main(int argc, char **argv) {
    if (argc < 3) return 10;

    const char *fake_argv[] = {
        "game.exe",
        "--state", "save0.bin",
        "--qa-dump=out_dir",
        "--qa-warmup", "12",
        "--qa-frames=4",
        "--qa-audio-ms", "250",
        "--qa-headless"
    };
    RqaCliOptions opts;
    if (rqa_parse_cli_options((int)(sizeof(fake_argv) / sizeof(fake_argv[0])), fake_argv, &opts) != RQA_OK) return 11;
    if (!opts.enabled || !opts.qa_headless) return 12;
    if (opts.qa_warmup != 12u || opts.qa_frames != 4u || opts.qa_audio_ms != 250u) return 13;

    RqaBufHeader hdr;
    if (rqa_init_header(
            &hdr, 4u, 2u, 0u,
            RQA_FMT_RGBA8_UNORM, RQA_SEM_FINAL,
            7u, 2.0f, 0.1f, 500.0f,
            RQA_FLAG_TOP_LEFT_ORIGIN | RQA_FLAG_SRGB) != RQA_OK) {
        return 14;
    }
    if (rqa_validate_header(&hdr) != RQA_OK) return 15;

    uint8_t pixels[4 * 2 * 4];
    for (size_t i = 0; i < sizeof(pixels); i += 4) {
        pixels[i + 0] = 0x10u;
        pixels[i + 1] = 0x80u;
        pixels[i + 2] = 0xF0u;
        pixels[i + 3] = 0xFFu;
    }
    if (rqa_write_buf_file(argv[1], &hdr, pixels, sizeof(pixels)) != RQA_OK) {
        return 16;
    }

    float stereo[8] = { 0.25f, -0.25f, 1.25f, -1.25f, 0.5f, 0.5f, 0.0f, 0.0f };
    if (rqa_write_wav_f32_stereo(argv[2], 48000u, stereo, 4u) != RQA_OK) {
        return 17;
    }
    return 0;
}
"#;
    std::fs::write(&c_src, shared_source).unwrap();
    std::fs::write(&cpp_src, shared_source).unwrap();

    let cc = find_compiler(&["x86_64-w64-mingw32-clang.exe", "clang", "gcc"])
        .expect("C11 compiler (clang/gcc) must be available on PATH");
    let cxx = find_compiler(&["x86_64-w64-mingw32-clang++.exe", "clang++", "g++"])
        .expect("C++20 compiler (clang++/g++) must be available on PATH");

    // Compile C11 strictly with -Wall -Wextra -Werror -pedantic
    let c_out = Command::new(&cc)
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        c_out.status.success(),
        "C11 compile failed ({cc}): {}",
        String::from_utf8_lossy(&c_out.stderr)
    );

    // Compile C++20 strictly with -Wall -Wextra -Werror -pedantic
    let cpp_out = Command::new(&cxx)
        .args([
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-I",
            include_dir.to_str().unwrap(),
            cpp_src.to_str().unwrap(),
            "-o",
            cpp_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cpp_out.status.success(),
        "C++20 compile failed ({cxx}): {}",
        String::from_utf8_lossy(&cpp_out.stderr)
    );

    // Run compiled C11 binary and verify Rust reads its .rqabuf + WAV header
    let run_c = Command::new(&c_exe)
        .args([out_buf.to_str().unwrap(), out_wav.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        run_c.status.success(),
        "C11 test binary failed with {:?}",
        run_c.status
    );

    let buf = MmapRqaBuffer::open(&out_buf).unwrap();
    assert_eq!(buf.width(), 4);
    assert_eq!(buf.height(), 2);
    assert_eq!(buf.header().frame_index, 7);
    assert_eq!(buf.semantic(), RqaSemantic::Final);
    assert_eq!(buf.read_rgba_srgb_u8(2, 1), [0x10, 0x80, 0xF0, 0xFF]);

    // Verify WAV RIFF/WAVE + WAVE_FORMAT_IEEE_FLOAT(3) + fact + data chunk
    let wav_bytes = std::fs::read(&out_wav).unwrap();
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes([wav_bytes[20], wav_bytes[21]]), 3); // IEEE float
    assert_eq!(&wav_bytes[38..42], b"fact");
    assert_eq!(&wav_bytes[50..54], b"data");
    // Verify pre-clamp 1.25f sample was preserved intact
    let sample_l1 = f32::from_le_bytes(wav_bytes[58 + 8..58 + 12].try_into().unwrap());
    assert!((sample_l1 - 1.25).abs() < 1e-6);

    // Run C++20 binary too
    let out_buf_cpp = dir.path().join("from_cpp.rqabuf");
    let out_wav_cpp = dir.path().join("from_cpp.wav");
    let run_cpp = Command::new(&cpp_exe)
        .args([out_buf_cpp.to_str().unwrap(), out_wav_cpp.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_cpp.status.success());
}

#[test]
fn manifest_strips_utf8_bom_and_helpers_reject_short_slices() {
    let dir = tempdir().unwrap();

    // UTF-8 BOM manifest must parse cleanly
    let bom_path = dir.path().join("bom_manifest.json");
    std::fs::write(
        &bom_path,
        "\u{feff}{\"schema_version\":1,\"project_id\":\"bom_proj\",\"scene_id\":\"bom_scene\"}",
    )
    .unwrap();
    let m = DumpManifest::from_file(&bom_path).unwrap();
    assert_eq!(m.project_id, "bom_proj");
    assert_eq!(m.scene_id, "bom_scene");

    // Empty file must return InvalidHeader rather than OS mmap error
    let empty_path = dir.path().join("empty.rqabuf");
    std::fs::write(&empty_path, b"").unwrap();
    assert!(matches!(
        MmapRqaBuffer::open(&empty_path),
        Err(FormatError::InvalidHeader(_))
    ));

    // All 5 write_rqabuf_* helpers must return Err instead of panicking on short slices
    let p = dir.path().join("short.rqabuf");
    assert!(
        write_rqabuf_rgba8(&p, 4, 4, 0, RqaSemantic::Final, 0, FLAG_TOP_LEFT_ORIGIN, &[[0; 4]; 3])
            .is_err()
    );
    assert!(
        write_rqabuf_rgba16f(&p, 4, 4, 0, RqaSemantic::Final, 0, FLAG_TOP_LEFT_ORIGIN, &[[0.0; 4]; 3])
            .is_err()
    );
    assert!(
        write_rqabuf_r32f(&p, 4, 4, 0, RqaSemantic::Depth, 0, FLAG_TOP_LEFT_ORIGIN, &[0.0; 3])
            .is_err()
    );
    assert!(
        write_rqabuf_r16f(&p, 4, 4, 0, RqaSemantic::Depth, 0, FLAG_TOP_LEFT_ORIGIN, &[0.0; 3])
            .is_err()
    );
    assert!(
        write_rqabuf_r8(&p, 4, 4, 0, RqaSemantic::AoRaw, 0, FLAG_TOP_LEFT_ORIGIN, &[0u8; 3])
            .is_err()
    );
}

#[test]
fn opens_png_transparently_and_parses_l10n_manifest() {
    let dir = tempdir().unwrap();
    let png_path = dir.path().join("frame.png");
    let mut img = image::RgbaImage::new(4, 3);
    img.put_pixel(2, 1, image::Rgba([10, 120, 240, 200]));
    img.save_with_format(&png_path, image::ImageFormat::Png)
        .unwrap();

    let buf = MmapRqaBuffer::open(&png_path).unwrap();
    assert_eq!(buf.width(), 4);
    assert_eq!(buf.height(), 3);
    assert!(buf.is_top_left());
    assert!(buf.is_srgb());
    assert_eq!(buf.read_rgba_srgb_u8(2, 1), [10, 120, 240, 200]);

    let m_path = dir.path().join("l10n_manifest.json");
    std::fs::write(
        &m_path,
        r#"{
            "schema_version": 1,
            "project_id": "l10n_fmt",
            "scene_id": "dlg_01",
            "l10n": {
                "target_lang": "pt-BR",
                "prepared_json_path": "prepared_pt-BR.json",
                "allow_eastern_chars": ["○", "×"],
                "expected_boxes": [{
                    "scene_id": "sc1",
                    "line_id": "l1",
                    "expected_text": "Olá!",
                    "roi": [4, 8, 120, 32]
                }]
            }
        }"#,
    )
    .unwrap();
    let parsed = DumpManifest::from_file(&m_path).unwrap();
    let l10n = parsed.l10n.as_ref().unwrap();
    assert_eq!(l10n.target_lang.as_deref(), Some("pt-BR"));
    assert_eq!(l10n.allow_eastern_chars, vec!['○', '×']);
    assert_eq!(
        l10n.resolve_prepared_json(dir.path()),
        Some(dir.path().join("prepared_pt-BR.json"))
    );
    assert_eq!(l10n.expected_boxes[0].border_inset_px, 2);
}

#[test]
fn workspace_cargo_lock_has_zero_cc_crate() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("../..").join("Cargo.lock");
    let lock_text = std::fs::read_to_string(&lock_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", lock_path.display()));
    assert!(
        !lock_text.contains("name = \"cc\""),
        "Cargo.lock must NEVER contain `name = \"cc\"` (zero C-build invariant violated)"
    );
}

#[test]
fn lut_conversion_matches_powf_within_1_lsb_and_fast_row_paths() {
    // 1. Exhaustive 65,536-entry f16 LUT accuracy vs IEC 61966-2-1 powf
    for bits in 0u32..=65535 {
        let v = f16::from_bits(bits as u16).to_f32();
        let expected = if !v.is_finite() {
            255
        } else if v <= 0.0 {
            0
        } else if v >= 1.0 {
            255
        } else {
            (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as u8
        };
        let actual = f16_bits_to_srgb_u8(bits as u16);
        assert!(
            actual.abs_diff(expected) <= 1,
            "f16 LUT mismatch at bits=0x{bits:04x} (v={v}): actual={actual} expected={expected}"
        );
    }

    // 2. 4096-entry f32 LUT accuracy vs IEC 61966-2-1 powf
    for i in 0..=20_000 {
        let v = i as f32 / 20_000.0;
        let expected = (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as u8;
        let actual = f32_linear_to_srgb_u8(v);
        assert!(
            actual.abs_diff(expected) <= 1,
            "f32 LUT mismatch at v={v}: actual={actual} expected={expected}"
        );
    }
    assert_eq!(f32_linear_to_srgb_u8(f32::NAN), 255);
    assert_eq!(f32_linear_to_srgb_u8(f32::INFINITY), 255);
    assert_eq!(f32_linear_to_srgb_u8(f32::NEG_INFINITY), 255);
    assert_eq!(f32_linear_to_srgb_u8(-0.25), 0);
    assert_eq!(f32_linear_to_srgb_u8(1.5), 255);

    // 3. Fast bulk conversions for Rgba8Unorm+sRGB, Bgra8Unorm+sRGB, and Rgba16f
    let dir = tempdir().unwrap();

    // Bgra8Unorm + sRGB + bottom-left flip + unaligned pitch
    let bgra_path = dir.path().join("bgra.rqabuf");
    let hdr_bgra = RqaBufHeader::new(
        2,
        2,
        11, // unaligned > 2*4
        RqaPixelFormat::Bgra8Unorm,
        RqaSemantic::Final,
        0,
        1.0,
        0.1,
        1000.0,
        FLAG_SRGB, // bottom-left origin
    )
    .unwrap();
    let mut bgra_payload = vec![0u8; 22];
    // Physical row 0 (bottom -> logical row 1): B=10, G=20, R=30, A=128
    bgra_payload[0..4].copy_from_slice(&[10, 20, 30, 128]);
    bgra_payload[4..8].copy_from_slice(&[40, 50, 60, 200]);
    // Physical row 1 (top -> logical row 0): B=70, G=80, R=90, A=64
    bgra_payload[11..15].copy_from_slice(&[70, 80, 90, 64]);
    bgra_payload[15..19].copy_from_slice(&[100, 110, 120, 255]);
    write_rqabuf(&bgra_path, &hdr_bgra, &bgra_payload).unwrap();

    let bgra_buf = MmapRqaBuffer::open(&bgra_path).unwrap();
    assert_eq!(
        bgra_buf.to_rgba8_srgb_vec(),
        vec![
            90, 80, 70, 64, 120, 110, 100, 255, // logical row 0
            30, 20, 10, 128, 60, 50, 40, 200, // logical row 1
        ]
    );
    assert_eq!(
        bgra_buf.to_rgb_opaque_rgba8_vec(),
        vec![
            90, 80, 70, 255, 120, 110, 100, 255,
            30, 20, 10, 255, 60, 50, 40, 255,
        ]
    );

    // Rgba16f bulk conversion matches read_rgba_srgb_u8
    let f16_path = dir.path().join("f16.rqabuf");
    let f16_pixels = vec![
        [0.0, 0.25, 0.5, 0.5],
        [f32::NAN, -0.5, 1.5, 1.0],
        [0.002, 0.1, 0.9, 0.25],
        [f32::INFINITY, f32::NEG_INFINITY, 0.75, 0.0],
    ];
    write_rqabuf_rgba16f(
        &f16_path,
        2,
        2,
        0,
        RqaSemantic::Final,
        0,
        FLAG_TOP_LEFT_ORIGIN,
        &f16_pixels,
    )
    .unwrap();
    let f16_buf = MmapRqaBuffer::open(&f16_path).unwrap();
    let bulk = f16_buf.to_rgba8_srgb_vec();
    let bulk_opaque = f16_buf.to_rgb_opaque_rgba8_vec();
    for y in 0..2 {
        for x in 0..2 {
            let idx = (y * 2 + x) * 4;
            let px = f16_buf.read_rgba_srgb_u8(x as u32, y as u32);
            assert_eq!(&bulk[idx..idx + 4], &px);
            assert_eq!(&bulk_opaque[idx..idx + 4], &[px[0], px[1], px[2], 255]);
        }
    }
}
