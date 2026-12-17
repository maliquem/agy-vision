use av_audio::{audit_audio, write_wav_f32_stereo};
use std::f64::consts::PI;
use tempfile::tempdir;

fn synth_chord(sample_rate: u32, duration_s: f64, pitch_scale: f64, amp: f32) -> Vec<f32> {
    let frames = (sample_rate as f64 * duration_s) as usize;
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / sample_rate as f64;
        let s = (0.5 * (2.0 * PI * 440.0 * pitch_scale * t).sin()
            + 0.3 * (2.0 * PI * 660.0 * pitch_scale * t).sin()
            + 0.2 * (2.0 * PI * 880.0 * pitch_scale * t).sin()) as f32
            * amp;
        out.push(s);
        out.push(s);
    }
    out
}

#[test]
fn clean_audio_passes_all_rules() {
    let dir = tempdir().unwrap();
    let wav = dir.path().join("clean.wav");
    let ref_wav = dir.path().join("ref.wav");

    let samples = synth_chord(48_000, 0.5, 1.0, 0.5);
    write_wav_f32_stereo(&wav, 48_000, &samples).unwrap();
    write_wav_f32_stereo(&ref_wav, 48_000, &samples).unwrap();

    let report = audit_audio(&wav, Some(&ref_wav), 0).unwrap();
    assert!(report.passed, "expected clean audio to pass: {:#?}", report.findings);
    assert_eq!(report.findings.len(), 4);
}

#[test]
fn true_peak_clip_click_pop_and_48000_44100_pitch_drift_trigger() {
    let dir = tempdir().unwrap();
    let ref_wav = dir.path().join("ref.wav");
    let bad_wav = dir.path().join("bad.wav");

    let ref_samples = synth_chord(48_000, 0.6, 1.0, 0.5);
    write_wav_f32_stereo(&ref_wav, 48_000, &ref_samples).unwrap();

    // Synthesize with 48000/44100 pitch drift (~+146.7 cents)
    let ratio = 48_000.0 / 44_100.0;
    let mut bad_samples = synth_chord(48_000, 0.6, ratio, 0.5);

    // Inject 1-sample click impulse at frame 12000 (250 ms) AND peak 1.18f at frame 18000 (375 ms)
    bad_samples[12_000 * 2] += 0.65; // crisp single-sample click
    // Smooth peak reaching 1.18f (pre-clamp IEEE float)
    for k in 0..64 {
        let env = (PI * k as f64 / 64.0).sin() as f32;
        let idx = (18_000 + k) * 2;
        bad_samples[idx] = 1.18 * env;
        bad_samples[idx + 1] = 1.18 * env;
    }
    write_wav_f32_stereo(&bad_wav, 48_000, &bad_samples).unwrap();

    let report = audit_audio(&bad_wav, Some(&ref_wav), 0).unwrap();
    assert!(!report.passed);

    let tp = report
        .findings
        .iter()
        .find(|f| f.rule_id == "AUD_TRUE_PEAK_CLIP")
        .unwrap();
    assert!(!tp.passed, "expected AUD_TRUE_PEAK_CLIP failure");
    assert!(
        tp.metric_value > 1.3,
        "expected peak > +1.3 dBFS for 1.18f, got {}",
        tp.metric_value
    );

    let click = report
        .findings
        .iter()
        .find(|f| f.rule_id == "AUD_CLICK_POP")
        .unwrap();
    assert!(!click.passed, "expected AUD_CLICK_POP failure");
    assert!(click.event_count >= 1);

    let drift = report
        .findings
        .iter()
        .find(|f| f.rule_id == "AUD_PITCH_DRIFT")
        .unwrap();
    assert!(!drift.passed, "expected AUD_PITCH_DRIFT failure");
    assert!(
        (drift.metric_value - 146.7).abs() < 4.0,
        "expected ~+146.7 cents drift for 48000/44100, got {:.2}",
        drift.metric_value
    );
    assert!(drift.message.contains("44.1 kHz"));
}

#[test]
fn underrun_gap_triggers_on_waveform_zero_gap_and_telemetry() {
    let dir = tempdir().unwrap();
    let wav = dir.path().join("underrun.wav");

    let mut samples = synth_chord(48_000, 0.5, 1.0, 0.45);
    // Zero out 5 ms (240 frames) right in the middle of active audio
    for f in 10_000..10_240 {
        samples[f * 2] = 0.0;
        samples[f * 2 + 1] = 0.0;
    }
    write_wav_f32_stereo(&wav, 48_000, &samples).unwrap();

    let rep_wave = audit_audio(&wav, None, 0).unwrap();
    let gap = rep_wave
        .findings
        .iter()
        .find(|f| f.rule_id == "AUD_UNDERRUN_GAP")
        .unwrap();
    assert!(!gap.passed, "expected waveform zero-gap detection");
    assert!(gap.event_count >= 1);
    assert!((gap.metric_value - 5.0).abs() < 0.5);

    // Telemetry underrun alone must also fail even on clean audio
    let clean_wav = dir.path().join("clean_telem.wav");
    write_wav_f32_stereo(&clean_wav, 48_000, &synth_chord(48_000, 0.2, 1.0, 0.4)).unwrap();
    let rep_telem = audit_audio(&clean_wav, None, 3).unwrap();
    let gap_telem = rep_telem
        .findings
        .iter()
        .find(|f| f.rule_id == "AUD_UNDERRUN_GAP")
        .unwrap();
    assert!(!gap_telem.passed);
    assert_eq!(gap_telem.event_count, 3);
}

#[test]
fn low_sample_rate_and_nan_audio_stay_safe_and_json_finite() {
    let dir = tempdir().unwrap();
    let wav = dir.path().join("edge.wav");
    let ref_wav = dir.path().join("edge_ref.wav");

    let mut samples = vec![0.1f32; 64];
    samples[10] = f32::NAN;
    write_wav_f32_stereo(&wav, 100, &samples).unwrap();
    write_wav_f32_stereo(&ref_wav, 100, &[0.1f32; 64]).unwrap();

    let report = audit_audio(&wav, Some(&ref_wav), 0).unwrap();
    assert!(!report.passed);
    assert_eq!(report.findings.len(), 4);
    for f in &report.findings {
        assert!(f.metric_value.is_finite(), "non-finite metric in {}", f.rule_id);
        assert!(f.threshold.is_finite(), "non-finite threshold in {}", f.rule_id);
        if let Some(ms) = f.first_event_ms {
            assert!(ms.is_finite(), "non-finite first_event_ms in {}", f.rule_id);
        }
    }
}
