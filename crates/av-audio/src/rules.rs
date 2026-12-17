use crate::{AudioError, Result};
use av_format::DumpManifest;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::path::Path;

const TRUE_PEAK_LINEAR_LIMIT: f64 = 1.0;
const CLICK_D2_ABS_FLOOR: f32 = 0.15;
const CLICK_MEDIAN_RATIO: f32 = 15.0;
const GAP_ZERO_EPS: f32 = 1e-6;
const GAP_ACTIVE_RMS_MIN: f32 = 0.01;
const PITCH_DRIFT_CENTS_MAX: f64 = 15.0;
const PITCH_CORR_MIN: f64 = 0.25;

#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl AudioBuffer {
    pub fn frame_count(&self) -> usize {
        self.channels.first().map(Vec::len).unwrap_or(0)
    }

    pub fn to_mono(&self) -> Vec<f32> {
        let frames = self.frame_count();
        let ch_count = self.channels.len().max(1) as f32;
        let mut mono = vec![0.0f32; frames];
        for ch in &self.channels {
            for (dst, &s) in mono.iter_mut().zip(ch.iter()) {
                *dst += s / ch_count;
            }
        }
        mono
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioFinding {
    pub rule_id: String,
    pub passed: bool,
    pub severity: String,
    pub message: String,
    pub metric_value: f64,
    pub threshold: f64,
    pub event_count: u64,
    pub first_event_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAuditReport {
    pub passed: bool,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_ms: f64,
    pub findings: Vec<AudioFinding>,
}

/// Reads an IEEE Float32 (or PCM fallback) WAV file into de-interleaved f32 channels without clamping.
pub fn read_wav_f32(path: impl AsRef<Path>) -> Result<AudioBuffer> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let ch_count = spec.channels as usize;
    if ch_count == 0 || spec.sample_rate == 0 {
        return Err(AudioError::InvalidAudio(
            "WAV has 0 channels or 0 sample rate".into(),
        ));
    }

    let mut channels = vec![Vec::new(); ch_count];
    match spec.sample_format {
        SampleFormat::Float => {
            for (idx, sample) in reader.samples::<f32>().enumerate() {
                channels[idx % ch_count].push(sample?);
            }
        }
        SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err(AudioError::InvalidAudio(format!(
                    "unsupported PCM bits_per_sample: {}",
                    spec.bits_per_sample
                )));
            }
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            for (idx, sample) in reader.samples::<i32>().enumerate() {
                channels[idx % ch_count].push(sample? as f32 / scale);
            }
        }
    }

    let min_len = channels.iter().map(Vec::len).min().unwrap_or(0);
    for ch in &mut channels {
        ch.truncate(min_len);
    }

    Ok(AudioBuffer {
        sample_rate: spec.sample_rate,
        channels,
    })
}

/// Writes an interleaved stereo IEEE Float32 pre-clamp WAV file (for tests & tooling).
pub fn write_wav_f32_stereo(
    path: impl AsRef<Path>,
    sample_rate: u32,
    interleaved_stereo: &[f32],
) -> Result<()> {
    if !interleaved_stereo.len().is_multiple_of(2) {
        return Err(AudioError::InvalidAudio(
            "interleaved stereo buffer length must be even".into(),
        ));
    }
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &s in interleaved_stereo {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Builds a 4-phase, 12-tap/phase Blackman-windowed sinc polyphase FIR filter with unit DC gain.
fn build_polyphase_4x_fir() -> [[f32; 12]; 4] {
    let mut phases = [[0.0f32; 12]; 4];
    for (p, coeffs) in phases.iter_mut().enumerate() {
        if p == 0 {
            coeffs[5] = 1.0;
            continue;
        }
        let frac = p as f64 / 4.0;
        let mut sum = 0.0f64;
        let mut tmp = [0.0f64; 12];
        for (i, slot) in tmp.iter_mut().enumerate() {
            let k = i as f64 - 5.0; // -5..=+6
            let x = k - frac;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            // Smooth Blackman window spanning 12 taps
            let u = (i as f64 + 0.5) / 12.0;
            let win = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
            let val = sinc * win;
            *slot = val;
            sum += val;
        }
        for (dst, &v) in coeffs.iter_mut().zip(tmp.iter()) {
            *dst = (v / sum) as f32;
        }
    }
    phases
}

fn rule_true_peak_clip(audio: &AudioBuffer) -> AudioFinding {
    let fir = build_polyphase_4x_fir();
    let mut max_peak = 0.0f64;
    let mut has_non_finite = false;
    let mut clip_events = 0u64;
    let mut first_clip_frame: Option<usize> = None;

    for ch in &audio.channels {
        let n = ch.len();
        for i in 0..n {
            let mut frame_clipped = false;
            for coeffs in &fir {
                let mut acc = 0.0f32;
                for (tap, &c) in coeffs.iter().enumerate() {
                    let src_idx = (i as isize + tap as isize - 5).clamp(0, (n - 1) as isize);
                    acc += ch[src_idx as usize] * c;
                }
                let abs_v = acc.abs() as f64;
                if !abs_v.is_finite() {
                    has_non_finite = true;
                    frame_clipped = true;
                } else {
                    if abs_v > max_peak {
                        max_peak = abs_v;
                    }
                    if abs_v > TRUE_PEAK_LINEAR_LIMIT {
                        frame_clipped = true;
                    }
                }
            }
            if frame_clipped {
                clip_events += 1;
                if first_clip_frame.is_none() || first_clip_frame.is_some_and(|f| i < f) {
                    first_clip_frame = Some(i);
                }
            }
        }
    }

    let peak_dbfs = if has_non_finite {
        999.0
    } else {
        20.0 * max_peak.max(1e-12).log10()
    };
    let passed = !has_non_finite && max_peak <= TRUE_PEAK_LINEAR_LIMIT;
    let first_event_ms = first_clip_frame.map(|f| f as f64 * 1000.0 / audio.sample_rate as f64);

    AudioFinding {
        rule_id: "AUD_TRUE_PEAK_CLIP".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            format!("4x True Peak {peak_dbfs:.2} dBFS ({max_peak:.4}) within 0.0 dBFS limit")
        } else if has_non_finite {
            format!(
                "4x True Peak clipping detected: non-finite (NaN/Inf) sample(s) across {clip_events} sample(s)"
            )
        } else {
            format!(
                "4x True Peak clipping detected: {peak_dbfs:+.2} dBFS ({max_peak:.4} > 1.0000) across {clip_events} sample(s)"
            )
        },
        metric_value: peak_dbfs,
        threshold: 0.0,
        event_count: clip_events,
        first_event_ms,
    }
}

fn rule_click_pop(audio: &AudioBuffer) -> AudioFinding {
    let mut click_count = 0u64;
    let mut max_ratio = 0.0f64;
    let mut first_click_frame: Option<usize> = None;

    for ch in &audio.channels {
        let n = ch.len();
        if n < 5 {
            continue;
        }
        let mut d2 = vec![0.0f32; n];
        for i in 2..n {
            d2[i] = (ch[i] - 2.0 * ch[i - 1] + ch[i - 2]).abs();
        }

        let mut last_click_idx: Option<usize> = None;
        let mut neighbors = [0.0f32; 32];

        for i in 2..n.saturating_sub(2) {
            let val = d2[i];
            if val <= CLICK_D2_ABS_FLOOR {
                continue;
            }
            // Gather up to 16 neighbors on each side excluding [i-2..=i+2] and synthetic d2[0..2]
            let mut count = 0usize;
            let left_end = i.saturating_sub(2);
            let left_start = left_end.saturating_sub(16).max(2);
            if left_start < left_end {
                for &v in &d2[left_start..left_end] {
                    neighbors[count] = v;
                    count += 1;
                }
            }
            let right_start = (i + 3).min(n);
            let right_end = (right_start + 16).min(n);
            for &v in &d2[right_start..right_end] {
                neighbors[count] = v;
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let slice = &mut neighbors[..count];
            slice.sort_by(|a, b| a.total_cmp(b));
            let med = slice[count / 2];
            let threshold = (med * CLICK_MEDIAN_RATIO).max(CLICK_D2_ABS_FLOOR);
            if val > threshold {
                let ratio = (val / med.max(1e-6)) as f64;
                let ratio = if ratio.is_finite() { ratio } else { 1e6 };
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
                // Collapse adjacent samples of the same click impulse into one event
                if last_click_idx.is_none_or(|prev| i > prev + 4) {
                    click_count += 1;
                    if first_click_frame.is_none() || first_click_frame.is_some_and(|f| i < f) {
                        first_click_frame = Some(i);
                    }
                }
                last_click_idx = Some(i);
            }
        }
    }

    let passed = click_count == 0;
    let first_event_ms = first_click_frame.map(|f| f as f64 * 1000.0 / audio.sample_rate as f64);

    AudioFinding {
        rule_id: "AUD_CLICK_POP".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            "No impulsive click/pop transients detected".into()
        } else {
            format!(
                "Detected {click_count} click/pop transient(s) via 2nd-derivative local median (max ratio={max_ratio:.1}x)"
            )
        },
        metric_value: max_ratio,
        threshold: CLICK_MEDIAN_RATIO as f64,
        event_count: click_count,
        first_event_ms,
    }
}

fn rms_window(audio: &AudioBuffer, start: usize, end: usize) -> f32 {
    if start >= end || audio.channels.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for ch in &audio.channels {
        for &s in &ch[start..end] {
            sum_sq += (s as f64) * (s as f64);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt() as f32
    }
}

fn rule_underrun_gap(audio: &AudioBuffer, telemetry_underruns: u64) -> AudioFinding {
    let frames = audio.frame_count();
    let min_gap_samples = ((audio.sample_rate as usize) / 1000).max(32);
    let rms_span = ((audio.sample_rate as usize) / 100).max(64); // 10 ms context window

    let mut gap_count = 0u64;
    let mut longest_gap_ms = 0.0f64;
    let mut first_gap_frame: Option<usize> = None;

    let mut i = 0usize;
    while i < frames {
        let is_zero = audio
            .channels
            .iter()
            .all(|ch| ch[i].abs() <= GAP_ZERO_EPS);
        if !is_zero {
            i += 1;
            continue;
        }
        let start = i;
        while i < frames
            && audio
                .channels
                .iter()
                .all(|ch| ch[i].abs() <= GAP_ZERO_EPS)
        {
            i += 1;
        }
        let len = i - start;
        if len >= min_gap_samples && start > 0 && i < frames {
            let pre_start = start.saturating_sub(rms_span);
            let post_end = (i + rms_span).min(frames);
            let pre_rms = rms_window(audio, pre_start, start);
            let post_rms = rms_window(audio, i, post_end);
            if pre_rms >= GAP_ACTIVE_RMS_MIN && post_rms >= GAP_ACTIVE_RMS_MIN {
                gap_count += 1;
                let dur_ms = len as f64 * 1000.0 / audio.sample_rate as f64;
                if dur_ms > longest_gap_ms {
                    longest_gap_ms = dur_ms;
                }
                if first_gap_frame.is_none() {
                    first_gap_frame = Some(start);
                }
            }
        }
    }

    let total_events = telemetry_underruns + gap_count;
    let passed = total_events == 0;
    let first_event_ms = first_gap_frame.map(|f| f as f64 * 1000.0 / audio.sample_rate as f64);

    AudioFinding {
        rule_id: "AUD_UNDERRUN_GAP".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message: if passed {
            "No audio ring underruns or digital-zero gaps detected".into()
        } else {
            format!(
                "Audio underrun detected: telemetry.audio_ring_underruns={telemetry_underruns}, waveform zero-gaps={gap_count} (longest={longest_gap_ms:.2} ms)"
            )
        },
        metric_value: if gap_count > 0 {
            longest_gap_ms
        } else {
            telemetry_underruns as f64
        },
        threshold: 0.0,
        event_count: total_events,
        first_event_ms,
    }
}

/// Computes an averaged Hann-windowed log-frequency magnitude profile at 1 cent/bin
/// spanning `f_min = 50 Hz` to `f_max = 8000 Hz` via `realfft`.
fn log_freq_profile_1cent(mono: &[f32], sample_rate: u32) -> Vec<f64> {
    let fft_len: usize = 16384;
    let hop = fft_len / 2;
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    let window: Vec<f32> = (0..fft_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / fft_len as f64).cos()) as f32)
        .collect();

    let num_bins = spectrum.len();
    let mut avg_mag = vec![0.0f64; num_bins];
    let mut frames_acc = 0usize;

    let mut offset = 0usize;
    loop {
        input.fill(0.0);
        let avail = mono.len().saturating_sub(offset).min(fft_len);
        for i in 0..avail {
            let s = mono[offset + i];
            input[i] = if s.is_finite() { s * window[i] } else { 0.0 };
        }
        let _ = r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch);
        for (dst, c) in avg_mag.iter_mut().zip(spectrum.iter()) {
            *dst += ((c.re as f64).hypot(c.im as f64)) / (fft_len as f64);
        }
        frames_acc += 1;
        if offset + fft_len >= mono.len() {
            break;
        }
        offset += hop;
    }

    let inv_frames = 1.0 / (frames_acc.max(1) as f64);
    for v in &mut avg_mag {
        *v *= inv_frames;
    }

    let f_min = 50.0f64;
    let f_max = 8000.0f64.min(sample_rate as f64 * 0.48);
    let cent_bins = (1200.0 * (f_max / f_min).log2()).floor().max(1.0) as usize;
    let hz_per_bin = sample_rate as f64 / fft_len as f64;

    let mut profile = vec![0.0f64; cent_bins];
    for (c, slot) in profile.iter_mut().enumerate() {
        let freq = f_min * 2.0f64.powf(c as f64 / 1200.0);
        let pos = freq / hz_per_bin;
        let idx = pos.floor() as usize;
        let frac = pos - idx as f64;
        if idx + 1 < avg_mag.len() {
            let mag = avg_mag[idx] * (1.0 - frac) + avg_mag[idx + 1] * frac;
            *slot = (1.0 + mag * 1000.0).ln();
        }
    }

    // Zero-mean and L2-normalize
    let mean = profile.iter().sum::<f64>() / profile.len() as f64;
    let mut norm_sq = 0.0f64;
    for v in &mut profile {
        *v -= mean;
        norm_sq += *v * *v;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for v in &mut profile {
            *v /= norm;
        }
    }
    profile
}

fn rule_pitch_drift(test: &AudioBuffer, reference: &AudioBuffer) -> AudioFinding {
    let test_prof = log_freq_profile_1cent(&test.to_mono(), test.sample_rate);
    let ref_prof = log_freq_profile_1cent(&reference.to_mono(), reference.sample_rate);
    let len = test_prof.len().min(ref_prof.len());
    let max_shift: isize = (len as isize).saturating_sub(1).min(600);

    let corr_at = |shift: isize| -> f64 {
        let start = if shift < 0 { (-shift) as usize } else { 0 };
        let end = if shift > 0 {
            len.saturating_sub(shift as usize)
        } else {
            len
        };
        if start >= end {
            return 0.0;
        }
        let test_start = (start as isize + shift) as usize;
        let count = end - start;
        ref_prof[start..start + count]
            .iter()
            .zip(&test_prof[test_start..test_start + count])
            .map(|(&r, &t)| r * t)
            .sum()
    };

    let mut best_shift = 0isize;
    let mut best_corr = f64::NEG_INFINITY;
    for shift in -max_shift..=max_shift {
        let c = corr_at(shift);
        if c > best_corr {
            best_corr = c;
            best_shift = shift;
        }
    }

    // Sub-cent parabolic interpolation around the integer peak
    let drift_cents = if best_shift > -max_shift && best_shift < max_shift {
        let y0 = corr_at(best_shift - 1);
        let y1 = best_corr;
        let y2 = corr_at(best_shift + 1);
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-12 {
            best_shift as f64 + 0.5 * (y0 - y2) / denom
        } else {
            best_shift as f64
        }
    } else {
        best_shift as f64
    };

    let classic_441_48 = (drift_cents.abs() - 146.7).abs() < 10.0;
    let passed = best_corr < PITCH_CORR_MIN || drift_cents.abs() <= PITCH_DRIFT_CENTS_MAX;

    let message = if passed {
        format!(
            "Pitch alignment within tolerance: {drift_cents:+.2} cents (corr={best_corr:.3})"
        )
    } else if classic_441_48 {
        format!(
            "Pitch drift {drift_cents:+.2} cents exceeds +/-{PITCH_DRIFT_CENTS_MAX:.1} cents (matches classic 44.1 kHz <-> 48 kHz ~146.7 cents mismatch; corr={best_corr:.3})"
        )
    } else {
        format!(
            "Pitch drift {drift_cents:+.2} cents exceeds +/-{PITCH_DRIFT_CENTS_MAX:.1} cents (corr={best_corr:.3})"
        )
    };

    AudioFinding {
        rule_id: "AUD_PITCH_DRIFT".into(),
        passed,
        severity: if passed { "info" } else { "error" }.into(),
        message,
        metric_value: drift_cents,
        threshold: PITCH_DRIFT_CENTS_MAX,
        event_count: u64::from(!passed),
        first_event_ms: None,
    }
}

pub fn audit_audio(
    wav_path: impl AsRef<Path>,
    reference_wav_path: Option<&Path>,
    telemetry_underruns: u64,
) -> Result<AudioAuditReport> {
    let audio = read_wav_f32(wav_path)?;
    let duration_ms = audio.frame_count() as f64 * 1000.0 / audio.sample_rate as f64;

    let mut findings = vec![
        rule_true_peak_clip(&audio),
        rule_click_pop(&audio),
        rule_underrun_gap(&audio, telemetry_underruns),
    ];

    if let Some(ref_path) = reference_wav_path {
        let reference = read_wav_f32(ref_path)?;
        findings.push(rule_pitch_drift(&audio, &reference));
    }

    let passed = findings.iter().all(|f| f.passed);
    Ok(AudioAuditReport {
        passed,
        sample_rate: audio.sample_rate,
        channels: audio.channels.len(),
        duration_ms,
        findings,
    })
}

pub fn audit_manifest_audio(
    manifest: &DumpManifest,
    base_dir: &Path,
) -> Result<Option<AudioAuditReport>> {
    if let Some(wav_path) = manifest.resolve_audio_wav(base_dir) {
        let ref_path = manifest.resolve_reference_wav(base_dir);
        let report = audit_audio(
            &wav_path,
            ref_path.as_deref(),
            manifest.telemetry.audio_ring_underruns,
        )?;
        Ok(Some(report))
    } else if manifest.telemetry.audio_ring_underruns > 0 {
        let underruns = manifest.telemetry.audio_ring_underruns;
        Ok(Some(AudioAuditReport {
            passed: false,
            sample_rate: 0,
            channels: 0,
            duration_ms: 0.0,
            findings: vec![AudioFinding {
                rule_id: "AUD_UNDERRUN_GAP".into(),
                passed: false,
                severity: "error".into(),
                message: format!(
                    "Telemetry reported {underruns} audio ring underrun(s) (no WAV attached)"
                ),
                metric_value: underruns as f64,
                threshold: 0.0,
                event_count: underruns,
                first_event_ms: None,
            }],
        }))
    } else {
        Ok(None)
    }
}
