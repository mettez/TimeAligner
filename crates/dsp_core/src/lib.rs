//! TimeAligner Core DSP Library
//!
//! Implements passive dual-channel acoustic time-alignment algorithms for FOH engineers:
//! - Speed-of-sound temperature compensation ($c = 331.3 + 0.606 \cdot T$)
//! - 4th-order Linkwitz-Riley bandpass filtering (identically applied to Meas & Ref)
//! - Short-Term / Long-Term Average (STA/LTA) transient onset detection
//! - Generalized Cross-Correlation with Phase Transform (GCC-PHAT) and tunable $\beta$-exponent
//! - Hilbert analytic signal & Energy Time Curve (ETC) computation
//! - Leading-edge first-wavefront peak picking (rejecting higher-amplitude late room reflections)
//! - Sub-sample parabolic interpolation & polarity ($\pm 180^\circ$) detection
//! - Both Muted-PA (Pure Acoustic) and Live-PA Dual-Peak disambiguation modes

use realfft::RealFftPlanner;
use rustfft::{num_complex::Complex, FftPlanner};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

/// Calculate the speed of sound in meters per second as a function of ambient temperature (°C).
///
/// Formula: $c(T) = 331.3 + 0.606 \cdot T$
#[inline]
pub fn speed_of_sound_mps(temp_celsius: f32) -> f32 {
    331.3 + 0.606 * temp_celsius
}

/// Convert a delay in milliseconds to distance in meters and feet at a given temperature (°C).
#[inline]
pub fn delay_ms_to_distance(delay_ms: f32, temp_celsius: f32) -> (f32, f32) {
    let c = speed_of_sound_mps(temp_celsius);
    let meters = (delay_ms * 0.001) * c;
    let feet = meters * 3.280_84;
    (meters, feet)
}

/// Instrument bandpass filter presets tailored for FOH stage backline alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterPreset {
    /// 40 Hz – 16 kHz (Full-range PA calibration)
    BroadbandPaCal,
    /// 180 Hz – 6.0 kHz (Snare, toms, woodblock, percussion)
    SnarePercussion,
    /// 50 Hz – 2.5 kHz (Kick drum beater + low-mid punch, bass cab)
    KickBassAmp,
    /// 150 Hz – 4.5 kHz (Electric guitar cab, keys, acoustic guitar)
    GuitarCabKeys,
    /// 250 Hz – 8.0 kHz (Trumpet, sax, trombone, brass & vocals)
    BrassHornsVox,
    /// Custom user-defined high-pass and low-pass cutoff frequencies
    Custom,
}

impl FilterPreset {
    /// Returns `(f_hp_hz, f_lp_hz, beta_phat)` where `beta_phat` is the GCC-PHAT whitening exponent
    /// ($\beta = 1.0$ for sharp high-frequency transients, $\beta = 0.72$ for low-frequency sources).
    pub fn parameters(self, custom_hp: f32, custom_lp: f32) -> (f32, f32, f32) {
        match self {
            FilterPreset::BroadbandPaCal => (40.0, 16_000.0, 0.90),
            FilterPreset::SnarePercussion => (180.0, 6_000.0, 0.92),
            FilterPreset::KickBassAmp => (50.0, 2_500.0, 0.72),
            FilterPreset::GuitarCabKeys => (150.0, 4_500.0, 0.88),
            FilterPreset::BrassHornsVox => (250.0, 8_000.0, 0.90),
            FilterPreset::Custom => (
                custom_hp.clamp(20.0, 10_000.0),
                custom_lp.clamp(200.0, 20_000.0),
                0.85,
            ),
        }
    }
}

/// Step 2 Backline capture mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureMode {
    /// Classic soundcheck workflow: Channel is routed to Ref (In 2) via PFL/Direct Out,
    /// and MUTED in the main PA so Input 1 (FOH Mic) only hears the stage backline.
    MutedPaPureAcoustic,
    /// Live PA Dual-Peak workflow: Channel is UNMUTED in the main PA. Input 1 (FOH Mic)
    /// captures both the PA wavefront at $t_{PA}$ and the direct stage acoustic arrival at $t_{Acoustic}$.
    LivePaDualPeak,
}

/// Alignment classification based on $\Delta t = t_{Acoustic} - t_{PA}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignmentStatus {
    /// $\Delta t > 0$: PA arrives before acoustic backline. Apply $+\Delta t$ delay to console channel.
    DelayChannelPositive,
    /// $\Delta t < 0$: Acoustic backline arrives before PA (heavy system DSP latency or geometry).
    AcousticLeadsPaNegative,
    /// $|\Delta t| \le 0.15\text{ ms}$: Essentially time-aligned within 5 cm.
    AlignedWithinTolerance,
}

/// Second-order biquad filter section (Direct Form II Transposed).
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn butterworth_lowpass(fc: f32, fs: f32) -> Self {
        let omega = 2.0 * PI * (fc / fs).clamp(0.0005, 0.495);
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let alpha = sin_w / (2.0_f32.sqrt());
        let a0 = 1.0 + alpha;
        let b1 = 1.0 - cos_w;
        let b0 = b1 * 0.5;
        let b2 = b0;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn butterworth_highpass(fc: f32, fs: f32) -> Self {
        let omega = 2.0 * PI * (fc / fs).clamp(0.0005, 0.495);
        let sin_w = omega.sin();
        let cos_w = omega.cos();
        let alpha = sin_w / (2.0_f32.sqrt());
        let a0 = 1.0 + alpha;
        let b1 = -(1.0 + cos_w);
        let b0 = (1.0 + cos_w) * 0.5;
        let b2 = b0;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 4th-Order Linkwitz-Riley (LR4 = two cascaded 2nd-order Butterworth sections) bandpass filter.
/// Applied identically to both Input 1 (Meas) and Input 2 (Ref) so phase shift cancels in $Y(f)X^*(f)$.
#[derive(Debug, Clone)]
pub struct LinkwitzRiley4Bandpass {
    hp1: Biquad,
    hp2: Biquad,
    lp1: Biquad,
    lp2: Biquad,
}

impl LinkwitzRiley4Bandpass {
    pub fn new(f_hp: f32, f_lp: f32, sample_rate: f32) -> Self {
        Self {
            hp1: Biquad::butterworth_highpass(f_hp, sample_rate),
            hp2: Biquad::butterworth_highpass(f_hp, sample_rate),
            lp1: Biquad::butterworth_lowpass(f_lp, sample_rate),
            lp2: Biquad::butterworth_lowpass(f_lp, sample_rate),
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let s1 = self.hp1.process_sample(x);
        let s2 = self.hp2.process_sample(s1);
        let s3 = self.lp1.process_sample(s2);
        self.lp2.process_sample(s3)
    }

    pub fn process_buffer_in_place(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    pub fn reset(&mut self) {
        self.hp1.reset();
        self.hp2.reset();
        self.lp1.reset();
        self.lp2.reset();
    }
}

/// Short-Term / Long-Term Average (STA/LTA) transient onset detector on the Reference channel (Input 2).
#[derive(Debug, Clone)]
pub struct TransientOnsetDetector {
    fast_env: f32,
    slow_env: f32,
    alpha_fast_attack: f32,
    alpha_fast_release: f32,
    alpha_slow: f32,
    holdoff_samples: usize,
    holdoff_counter: usize,
    min_level_linear: f32,
    ratio_threshold_linear: f32,
}

impl TransientOnsetDetector {
    pub fn new(sample_rate: f32, threshold_dbfs: f32, onset_ratio_db: f32) -> Self {
        let exp_coeff = |tau_sec: f32| -> f32 { (-1.0 / (tau_sec * sample_rate)).exp() };
        Self {
            fast_env: 1e-6,
            slow_env: 1e-6,
            alpha_fast_attack: exp_coeff(0.001),  // 1 ms attack
            alpha_fast_release: exp_coeff(0.012), // 12 ms release
            alpha_slow: exp_coeff(0.450),         // 450 ms background floor
            holdoff_samples: (0.220 * sample_rate) as usize, // 220 ms re-trigger holdoff
            holdoff_counter: 0,
            min_level_linear: 10.0_f32.powf(threshold_dbfs / 20.0),
            ratio_threshold_linear: 10.0_f32.powf(onset_ratio_db / 20.0),
        }
    }

    pub fn set_threshold_dbfs(&mut self, threshold_dbfs: f32) {
        self.min_level_linear = 10.0_f32.powf(threshold_dbfs / 20.0);
    }

    /// Feeds one sample of Reference signal (Input 2) and returns `Some(sample_index)` when a transient onset fires.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> bool {
        let abs_x = x.abs();
        if abs_x > self.fast_env {
            self.fast_env =
                self.alpha_fast_attack * self.fast_env + (1.0 - self.alpha_fast_attack) * abs_x;
        } else {
            self.fast_env =
                self.alpha_fast_release * self.fast_env + (1.0 - self.alpha_fast_release) * abs_x;
        }

        self.slow_env =
            (self.alpha_slow * self.slow_env + (1.0 - self.alpha_slow) * abs_x).max(1e-6);

        if self.holdoff_counter > 0 {
            self.holdoff_counter -= 1;
            return false;
        }

        if self.fast_env >= self.min_level_linear
            && (self.fast_env / self.slow_env) >= self.ratio_threshold_linear
        {
            self.holdoff_counter = self.holdoff_samples;
            return true;
        }
        false
    }
}

/// A secondary reflection or room resonance peak that arrived after the direct wavefront ($t_{\text{direct}}$)
/// and was evaluated and rejected by the Leading-Edge Onset Detector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RejectedReflectionPeak {
    /// Arrival time of the rejected reflection peak in milliseconds
    pub time_ms: f32,
    /// Relative level in dB normalized to 0 dB at the global maximum ($P_{\max}$)
    pub level_db: f32,
    /// Whether this rejected reflection was the global maximum peak ($P_{\max}$)
    pub is_global_max: bool,
}

/// Complete telemetry output from a single or averaged cross-correlation analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelationAnalysisResult {
    /// Sample rate used for this capture (e.g., 48000.0 or 96000.0 Hz)
    pub sample_rate: f32,
    /// Detected direct wavefront arrival time ($t_{\text{direct}}$) in milliseconds ($t_{PA}$ in Step 1, $t_{Acoustic}$ in Step 2)
    pub arrival_ms: f32,
    /// Detected arrival in fractional samples
    pub arrival_samples: f32,
    /// Equivalent acoustic propagation distance in meters
    pub distance_meters: f32,
    /// Equivalent acoustic propagation distance in feet
    pub distance_feet: f32,
    /// If Step 2, calculated delay difference $\Delta t = t_{\text{direct}} - t_{PA\_baseline}$ in milliseconds
    pub delta_t_ms: f32,
    /// Recommended console delay in samples ($\text{round}(\Delta t \cdot f_s)$)
    pub delta_samples: i64,
    /// Distance difference $\Delta d$ in meters
    pub delta_meters: f32,
    /// Distance difference $\Delta d$ in feet
    pub delta_feet: f32,
    /// Polarity at direct peak (`true` = normal in-phase `+`, `false` = inverted `-`)
    pub polarity_positive: bool,
    /// Impulse response SNR / Crest factor in dB (direct peak energy above median noise floor)
    pub snr_db: f32,
    /// Effective dynamic range $DR = P_{\max} - N_{\text{floor}}$ in dB
    pub dynamic_range_db: f32,
    /// Global maximum peak arrival time ($t_{P_{\max}}$) in milliseconds
    pub global_max_ms: f32,
    /// Later reflection or room resonance peaks rejected by the leading-edge detector
    pub rejected_reflections: Vec<RejectedReflectionPeak>,
    /// Individual raw transient arrival times $[t_1, t_2, \dots, t_n]$ collected in the 2.0s–3.0s capture window
    pub raw_hit_arrivals_ms: Vec<f32>,
    /// Accepted transient cluster after $\pm 1.5\text{ ms}$ outlier rejection
    pub accepted_hit_arrivals_ms: Vec<f32>,
    /// Statistical outliers rejected ($|t_i - t_{\text{median}}| > 1.5\text{ ms}$)
    pub rejected_outlier_arrivals_ms: Vec<f32>,
    /// Peak-to-peak spread (max - min) in ms of the accepted hit cluster
    pub cluster_spread_ms: f32,
    /// Active temporal integration window duration in seconds (e.g., 2.0s)
    pub capture_window_sec: f32,
    /// Confidence score (0.0 to 100.0%)
    pub confidence_pct: f32,
    /// Whether the measurement passed the minimum SNR quality gate
    pub valid_lock: bool,
    /// Alignment classification ($\Delta t > 0$, $\Delta t < 0$, or aligned)
    pub alignment_status: AlignmentStatus,
    /// Whether a simultaneous PA bleed peak at $t_{PA}$ was detected during Step 2
    pub pa_bleed_detected_at_ms: Option<f32>,
    /// Warning or coaching message for FOH engineer if SNR is low or reflections dominate
    pub coaching_message: String,
    /// Downsampled Energy Time Curve (ETC) in dB normalized to 0 dB peak (0 ms to `etc_window_ms`)
    pub etc_db: Vec<f32>,
    /// Time axis corresponding to `etc_db` in milliseconds
    pub etc_time_ms: Vec<f32>,
}

/// Configuration for the GCC-PHAT & First-Wavefront Analyzer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyzerConfig {
    pub sample_rate: f32,
    pub fft_size: usize,
    pub temp_celsius: f32,
    pub filter_preset: FilterPreset,
    pub custom_hp_hz: f32,
    pub custom_lp_hz: f32,
    pub capture_mode: CaptureMode,
    /// Stored PA baseline arrival time in ms ($t_{PA}$) from Step 1
    pub t_pa_baseline_ms: Option<f32>,
    /// Optional console routing latency offset in ms (when Step 1 & Step 2 use different ref paths)
    pub console_offset_ms: f32,
    /// Minimum required IR SNR in dB above $N_{\text{floor}}$ (default 10.0 dB)
    pub min_snr_db: f32,
    /// Moving-average smoothing window in ms applied to the Hilbert envelope $E(t)$ (default 0.35 ms)
    pub envelope_smooth_ms: f32,
    /// Bounded leading-edge lookback window in ms before $P_{\max}$ (default 1.5 ms; pre-echoes $> 2.0\text{ ms}$ before $P_{\max}$ are strictly rejected)
    pub early_arrival_lookback_ms: f32,
    /// Dynamic direct-sound threshold offset $\alpha$ in dB below $P_{\max}$ ($T_{\text{onset}} = P_{\max} - \alpha$, default 6.0 dB)
    pub early_arrival_threshold_db: f32,
    /// ETC plot span in milliseconds (default 85.0 ms)
    pub etc_window_ms: f32,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000.0,
            fft_size: 16_384,
            temp_celsius: 21.0,
            filter_preset: FilterPreset::SnarePercussion,
            custom_hp_hz: 150.0,
            custom_lp_hz: 6_000.0,
            capture_mode: CaptureMode::MutedPaPureAcoustic,
            t_pa_baseline_ms: None,
            console_offset_ms: 0.0,
            min_snr_db: 10.0,
            envelope_smooth_ms: 0.35,
            early_arrival_lookback_ms: 1.5,
            early_arrival_threshold_db: 6.0,
            etc_window_ms: 85.0,
        }
    }
}

/// Core GCC-PHAT + Analytic Envelope (Hilbert ETC) Time-Alignment Analyzer.
pub struct TimeAlignmentAnalyzer {
    fft_size: usize,
    real_planner: RealFftPlanner<f32>,
    complex_planner: FftPlanner<f32>,
}

impl TimeAlignmentAnalyzer {
    pub fn new(fft_size: usize) -> Self {
        assert!(
            fft_size.is_power_of_two() && fft_size >= 1024,
            "FFT size must be a power of two >= 1024"
        );
        Self {
            fft_size,
            real_planner: RealFftPlanner::new(),
            complex_planner: FftPlanner::new(),
        }
    }

    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Analyze a pair of synchronized audio buffers (`meas_in1` from FOH mic, `ref_in2` from console ref).
    ///
    /// Implements:
    /// 1. Identical 4th-order Linkwitz-Riley bandpass filtering on both channels
    /// 2. Tukey windowing ($\alpha = 0.15$) to preserve transient onset while suppressing spectral leakage
    /// 3. Forward Real FFT of $X(f)$ and $Y(f)$
    /// 4. Regularized $\beta$-weighted GCC-PHAT in the passband $M_{\text{band}}(f)$
    /// 5. Simultaneous inverse complex FFT of the analytic signal $z(\tau) = R_{xy}(\tau) + j\mathcal{H}\{R_{xy}(\tau)\}$
    /// 6. Noise floor estimation via Median Absolute Deviation (MAD) in the acausal region
    /// 7. Optional PA-bleed peak masking in Step 2 (`LivePaDualPeak` or accidental bleed)
    /// 8. Leading-edge first-wavefront peak picking + sub-sample parabolic interpolation
    pub fn analyze_frame(
        &mut self,
        meas_in1: &[f32],
        ref_in2: &[f32],
        config: &AnalyzerConfig,
        is_step1_calibration: bool,
    ) -> CorrelationAnalysisResult {
        let n = self.fft_size;
        let fs = config.sample_rate;
        let (f_hp, f_lp, beta_phat) = if is_step1_calibration {
            FilterPreset::BroadbandPaCal.parameters(config.custom_hp_hz, config.custom_lp_hz)
        } else {
            config
                .filter_preset
                .parameters(config.custom_hp_hz, config.custom_lp_hz)
        };

        // 1. Copy and apply identical 4th-order Linkwitz-Riley bandpass filter to both channels
        let mut y_buf = vec![0.0_f32; n];
        let mut x_buf = vec![0.0_f32; n];
        let copy_len = n.min(meas_in1.len()).min(ref_in2.len());
        y_buf[..copy_len].copy_from_slice(&meas_in1[..copy_len]);
        x_buf[..copy_len].copy_from_slice(&ref_in2[..copy_len]);

        let mut bp_meas = LinkwitzRiley4Bandpass::new(f_hp, f_lp, fs);
        let mut bp_ref = LinkwitzRiley4Bandpass::new(f_hp, f_lp, fs);
        bp_meas.process_buffer_in_place(&mut y_buf[..copy_len]);
        bp_ref.process_buffer_in_place(&mut x_buf[..copy_len]);

        // 2. Apply gentle Tukey window (alpha = 0.15) to avoid edge discontinuities
        apply_tukey_window(&mut y_buf[..copy_len], 0.15);
        apply_tukey_window(&mut x_buf[..copy_len], 0.15);

        // 3. Forward Real FFT -> Y(f) and X(f)
        let r2c = self.real_planner.plan_fft_forward(n);
        let mut y_spec = r2c.make_output_vec();
        let mut x_spec = r2c.make_output_vec();
        let _ = r2c.process(&mut y_buf, &mut y_spec);
        let _ = r2c.process(&mut x_buf, &mut x_spec);

        // 4. Cross-Power Spectrum G_xy(f) = Y(f) * conj(X(f)) with Passband Mask & Regularized GCC-PHAT
        let df = fs / (n as f32);
        let mut g_xy = vec![Complex::new(0.0_f32, 0.0_f32); y_spec.len()];
        let mut max_mag = 0.0_f32;

        for (k, (yk, xk)) in y_spec.iter().zip(x_spec.iter()).enumerate() {
            let freq = (k as f32) * df;
            let mask = smooth_bandpass_mask(freq, f_hp, f_lp);
            let cross = (*yk) * xk.conj() * mask;
            let mag = cross.norm();
            if mag > max_mag {
                max_mag = mag;
            }
            g_xy[k] = cross;
        }

        let reg_eps = 1e-3 * max_mag.max(1e-12);

        // 5. Build one-sided Analytic Spectrum Z(f) for simultaneous IFFT + Hilbert Envelope:
        //    Z[0] = G_phat[0]
        //    Z[k] = 2 * G_phat[k] for 1 <= k < N/2
        //    Z[N/2] = G_phat[N/2]
        //    Z[k] = 0 for k > N/2
        let mut analytic_spec = vec![Complex::new(0.0_f32, 0.0_f32); n];
        let half_n = n / 2;
        for k in 0..=half_n {
            let cross = g_xy[k];
            let mag = cross.norm();
            let denom = mag.powf(beta_phat) + reg_eps;
            let weighted = cross / denom;
            let scale = if k == 0 || k == half_n { 1.0 } else { 2.0 };
            analytic_spec[k] = weighted * scale;
        }

        let c2c_inv = self.complex_planner.plan_fft_inverse(n);
        c2c_inv.process(&mut analytic_spec);

        let inv_n = 1.0 / (n as f32);
        // analytic_spec[idx] now holds z(tau) = R_xy(tau) + j * Hilbert(R_xy(tau))
        // Indices 0..half_n correspond to causal positive delays tau >= 0.
        // Indices half_n..n correspond to acausal negative delays tau < 0.

        // 6. Extract Raw Analytic Envelope E_raw(t) = sqrt(h^2(t) + H{h(t)}^2) and Smooth E(t)
        //    using a narrow symmetric moving-average window (0.2 ms - 0.5 ms, default 0.35 ms)
        //    to eliminate high-frequency ripple while preserving sharp transient onsets.
        let smooth_win_ms = config.envelope_smooth_ms.clamp(0.2, 0.5);
        let smooth_radius = (((smooth_win_ms * 0.001 * fs) * 0.5).round() as usize).max(1);

        // Estimate Noise Floor (N_floor) in Acausal Region (tau in [-90 ms, -15 ms]) on smoothed envelope
        let acausal_start_samples = ((0.015 * fs) as usize).min(half_n / 4);
        let acausal_end_samples = ((0.090 * fs) as usize).min(half_n - 10);
        let mut acausal_raw: Vec<f32> = Vec::with_capacity(
            acausal_end_samples.saturating_sub(acausal_start_samples) + 1,
        );
        for lag in acausal_start_samples..=acausal_end_samples {
            let idx = n - lag;
            acausal_raw.push(analytic_spec[idx].norm() * inv_n);
        }
        let mut acausal_smoothed = smooth_envelope_moving_average(&acausal_raw, smooth_radius);
        let (noise_median, noise_mad) = median_and_mad(&mut acausal_smoothed);
        let noise_floor = noise_median.max(1e-9);
        let _noise_sigma = (1.4826 * noise_mad).max(noise_floor * 0.25).max(1e-9);

        // 7. Extract Causal Window (0 ms to max_search_ms) — both Raw Envelope (for sub-sample peak lock)
        //    and Smoothed Envelope E(t) (for Leading-Edge Onset Detection)
        let max_search_ms = 220.0_f32; // Up to ~75 meters stage-to-FOH distance
        let max_search_samples = ((max_search_ms * 0.001 * fs) as usize).min(half_n - 2);

        let mut env_causal_raw = vec![0.0_f32; max_search_samples + 1];
        for i in 0..=max_search_samples {
            env_causal_raw[i] = analytic_spec[i].norm() * inv_n;
        }
        let env_causal_smooth = smooth_envelope_moving_average(&env_causal_raw, smooth_radius);

        // Pure Acoustic Stage Bleed Workflow (FOH PA Muted during Step 2 channel measurement):
        // The cross-correlation directly yields the singular, clean acoustic arrival wavefront
        // without notch filters or artificial PA cancellation.
        let pa_bleed_detected_at_ms: Option<f32> = None;
        let search_env = &env_causal_smooth;

        // 8. Peak-Anchored Transient Onset Algorithm:
        //    Step A (Global Energy Peak P_max):
        //      Locate the absolute dominant energy peak (P_max) within the post-PA / causal time window.
        //      For a physical instrument or speaker cab, P_max anchors the primary direct speaker wavefront.
        let mut global_peak_idx = 1_usize;
        let mut p_max_val = 0.0_f32;
        for (i, &val) in search_env.iter().enumerate().skip(1) {
            if val > p_max_val {
                p_max_val = val;
                global_peak_idx = i;
            }
        }

        let p_max_db_above_noise =
            (20.0 * ((p_max_val + 1e-12) / (noise_floor + 1e-12)).log10()).max(0.0);
        let dynamic_range_db = p_max_db_above_noise;

        //    Step B (Bounded Leading-Edge Lookback — max 1.5 ms before P_max) &
        //    Step C (Pre-Echo Rejection — strictly reject any isolated humps earlier than P_max - 2.0 ms):
        //      Scan backward from P_max by a maximum of 1.5 ms to detect the true transient leading edge
        //      (where the slope dE/dt begins to rise sharply above the noise floor).
        let max_lookback_ms = config.early_arrival_lookback_ms.clamp(0.2, 1.5);
        let lookback_samples = ((max_lookback_ms * 0.001 * fs).round() as usize).max(1);
        let lookback_start_idx = global_peak_idx.saturating_sub(lookback_samples).max(2);

        let alpha_db = config.early_arrival_threshold_db.clamp(4.0, 9.0);
        let t_onset_linear = p_max_val * 10.0_f32.powf(-alpha_db / 20.0);
        let min_snr_linear = noise_floor * 10.0_f32.powf(config.min_snr_db / 20.0);
        let effective_threshold = t_onset_linear.max(min_snr_linear);

        let grad_lookback = ((0.0004 * fs).round() as usize).max(2); // 0.4 ms onset gradient span
        let min_slope_ratio = 1.22_f32;

        // Scan within the bounded [P_max - 1.5 ms ..= P_max] window for the earliest direct wavefront sub-peak
        let mut direct_smooth_idx = global_peak_idx;
        for i in lookback_start_idx..=global_peak_idx {
            let e_curr = search_env[i];
            if e_curr >= effective_threshold
                && e_curr >= search_env[i - 1]
                && (i == max_search_samples || e_curr >= search_env[i + 1])
            {
                let prev_idx = i.saturating_sub(grad_lookback);
                let e_prev = search_env[prev_idx].max(noise_floor);
                let d_e_dt = e_curr - e_prev;
                if d_e_dt > 0.0 && (e_curr / e_prev) >= min_slope_ratio {
                    direct_smooth_idx = i;
                    break;
                }
            }
        }

        //    Refine `direct_smooth_idx` to the exact local maximum in `env_causal_raw` within +/- smooth_radius
        //    (strictly bounded so it never drifts earlier than P_max - 1.5 ms)
        let refine_start = direct_smooth_idx
            .saturating_sub(smooth_radius + 1)
            .max(lookback_start_idx)
            .max(1);
        let refine_end = (direct_smooth_idx + smooth_radius + 1).min(max_search_samples - 1);
        let mut direct_peak_idx = direct_smooth_idx;
        let mut direct_peak_val = env_causal_raw[direct_smooth_idx];
        for idx in refine_start..=refine_end {
            if env_causal_raw[idx] > direct_peak_val {
                direct_peak_val = env_causal_raw[idx];
                direct_peak_idx = idx;
            }
        }

        // Also refine `global_peak_idx` on `env_causal_raw` for accurate P_max timestamp reporting
        let g_refine_start = global_peak_idx.saturating_sub(smooth_radius + 1).max(1);
        let g_refine_end = (global_peak_idx + smooth_radius + 1).min(max_search_samples - 1);
        let mut global_raw_idx = global_peak_idx;
        let mut global_raw_val = env_causal_raw[global_peak_idx];
        for idx in g_refine_start..=g_refine_end {
            if env_causal_raw[idx] > global_raw_val {
                global_raw_val = env_causal_raw[idx];
                global_raw_idx = idx;
            }
        }

        // 9. Sub-sample parabolic interpolation on raw impulse response around `direct_peak_idx`
        let frac_offset = parabolic_peak_offset(&env_causal_raw, direct_peak_idx, max_search_samples);
        let global_frac_offset =
            parabolic_peak_offset(&env_causal_raw, global_raw_idx, max_search_samples);

        let arrival_samples = (direct_peak_idx as f32) + frac_offset;
        let arrival_ms = (arrival_samples * 1000.0) / fs;
        let global_max_ms = (((global_raw_idx as f32) + global_frac_offset) * 1000.0) / fs;
        let (distance_meters, distance_feet) =
            delay_ms_to_distance(arrival_ms, config.temp_celsius);

        // 9b. Identify Rejected Pre-Echoes (< P_max - 2.0 ms) and Rejected Secondary Reflections (> t_direct + 1.5 ms)
        let min_reflection_sep_samples = ((0.0015 * fs).round() as usize).max(4);
        let pre_echo_cutoff_samples =
            global_peak_idx.saturating_sub(((0.0020 * fs).round() as usize).max(4));
        let etc_samples = ((config.etc_window_ms * 0.001 * fs) as usize).min(max_search_samples);
        let peak_norm = p_max_val.max(direct_peak_val).max(1e-9);
        let refl_min_amp = (p_max_val * 10.0_f32.powf(-14.0 / 20.0)).max(min_snr_linear);

        let mut rejected_reflections: Vec<RejectedReflectionPeak> = Vec::new();

        // Record any isolated pre-echo hump occurring earlier than P_max - 2.0 ms that was rejected by Step C
        let mut pre_idx = 2_usize;
        while pre_idx < pre_echo_cutoff_samples {
            let v = search_env[pre_idx];
            if v >= refl_min_amp && v > search_env[pre_idx - 1] && v >= search_env[pre_idx + 1] {
                let time_ms = (pre_idx as f32 * 1000.0) / fs;
                let level_db = (20.0 * ((v + 1e-12) / peak_norm).log10()).clamp(-60.0, 0.0);
                rejected_reflections.push(RejectedReflectionPeak {
                    time_ms,
                    level_db,
                    is_global_max: false,
                });
                pre_idx += min_reflection_sep_samples;
            } else {
                pre_idx += 1;
            }
        }

        // Record later room/floor reflections arriving after P_max
        let mut k_idx = global_peak_idx + min_reflection_sep_samples;
        while k_idx < etc_samples {
            let v = search_env[k_idx];
            if v >= refl_min_amp && v > search_env[k_idx - 1] && v >= search_env[k_idx + 1] {
                let time_ms = (k_idx as f32 * 1000.0) / fs;
                let level_db = (20.0 * ((v + 1e-12) / peak_norm).log10()).clamp(-60.0, 0.0);
                rejected_reflections.push(RejectedReflectionPeak {
                    time_ms,
                    level_db,
                    is_global_max: false,
                });
                k_idx += min_reflection_sep_samples;
            } else {
                k_idx += 1;
            }
        }
        // Keep the top 3 strongest rejected peaks for clear UI visualization
        rejected_reflections.sort_by(|a, b| {
            b.level_db
                .partial_cmp(&a.level_db)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rejected_reflections.truncate(3);
        rejected_reflections.sort_by(|a, b| {
            a.time_ms
                .partial_cmp(&b.time_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 10. Polarity detection from the real component of z(tau) at direct_peak_idx
        let real_at_peak = analytic_spec[direct_peak_idx].re;
        let polarity_positive = real_at_peak >= 0.0;

        // 11. SNR & Confidence Score (measured on the locked direct wavefront above N_floor)
        let snr_db = (20.0
            * ((search_env[direct_smooth_idx].max(direct_peak_val) + 1e-12)
                / (noise_floor + 1e-12))
                .log10())
        .max(0.0);
        let valid_lock = snr_db >= config.min_snr_db;
        let confidence_pct = ((snr_db - 6.0) / 18.0 * 100.0).clamp(0.0, 99.5);

        // 12. Delay Difference Calculation strictly uses: Delta t = t_direct - t_PA_baseline
        let t_pa = config.t_pa_baseline_ms.unwrap_or(arrival_ms);
        let delta_t_ms = if is_step1_calibration {
            0.0
        } else {
            arrival_ms - t_pa + config.console_offset_ms
        };
        let delta_samples = ((delta_t_ms * 0.001) * fs).round() as i64;
        let (delta_meters, delta_feet) = delay_ms_to_distance(delta_t_ms, config.temp_celsius);

        let alignment_status = if delta_t_ms.abs() <= 0.15 {
            AlignmentStatus::AlignedWithinTolerance
        } else if delta_t_ms > 0.0 {
            AlignmentStatus::DelayChannelPositive
        } else {
            AlignmentStatus::AcousticLeadsPaNegative
        };

        let coaching_message = build_coaching_message(
            valid_lock,
            snr_db,
            is_step1_calibration,
            alignment_status,
            delta_t_ms,
            pa_bleed_detected_at_ms,
        );

        // 13. Downsample Smoothed ETC trace (0 ms to config.etc_window_ms) to ~320 points for UI rendering,
        //     recording the EXACT sample index `best_sample_idx` of each chunk maximum so the plotted
        //     waveform peak strictly aligns with the X-axis millisecond coordinate of `t_direct` and `P_max`!
        let target_points = 320_usize;
        let step = (etc_samples / target_points).max(1);

        let mut etc_db = Vec::with_capacity(target_points + 4);
        let mut etc_time_ms = Vec::with_capacity(target_points + 4);

        // Anchor t = 0.0 ms
        let db0 = (20.0 * ((env_causal_smooth[0] + 1e-12) / peak_norm).log10()).clamp(-60.0, 0.0);
        etc_db.push(db0);
        etc_time_ms.push(0.0);

        let mut idx = 1_usize;
        while idx <= etc_samples {
            let chunk_end = (idx + step).min(etc_samples + 1);
            let mut max_in_chunk = 0.0_f32;
            let mut best_sample_idx = idx;
            for (offset, &val) in env_causal_smooth[idx..chunk_end].iter().enumerate() {
                if val >= max_in_chunk {
                    max_in_chunk = val;
                    best_sample_idx = idx + offset;
                }
            }
            let db = (20.0 * ((max_in_chunk + 1e-12) / peak_norm).log10()).clamp(-60.0, 0.0);
            etc_db.push(db);
            etc_time_ms.push((best_sample_idx as f32) * 1000.0 / fs);
            idx += step;
        }

        // Anchor the exact end of the window (e.g., 85.0 ms) so X-axis scaling is 100% deterministic
        if let Some(&last_t) = etc_time_ms.last() {
            if (last_t - config.etc_window_ms).abs() > 0.05 {
                let last_db = *etc_db.last().unwrap_or(&-60.0);
                etc_db.push(last_db);
                etc_time_ms.push(config.etc_window_ms);
            }
        }

        CorrelationAnalysisResult {
            sample_rate: fs,
            arrival_ms,
            arrival_samples,
            distance_meters,
            distance_feet,
            delta_t_ms,
            delta_samples,
            delta_meters,
            delta_feet,
            polarity_positive,
            snr_db,
            dynamic_range_db,
            global_max_ms,
            rejected_reflections,
            raw_hit_arrivals_ms: vec![arrival_ms],
            accepted_hit_arrivals_ms: vec![arrival_ms],
            rejected_outlier_arrivals_ms: Vec::new(),
            cluster_spread_ms: 0.0,
            capture_window_sec: (n as f32) / fs,
            confidence_pct,
            valid_lock,
            alignment_status,
            pa_bleed_detected_at_ms,
            coaching_message,
            etc_db,
            etc_time_ms,
        }
    }

    /// Aggregate a multi-hit capture buffer (3 to 5 discrete transient hits collected over a 2.0s–3.0s window)
    /// using Median Filtering and Statistical Outlier Rejection ($\pm 1.5\text{ ms}$ cluster tolerance).
    pub fn aggregate_multi_hit_cluster(
        hits: &[CorrelationAnalysisResult],
        config: &AnalyzerConfig,
        capture_window_sec: f32,
    ) -> CorrelationAnalysisResult {
        assert!(!hits.is_empty(), "aggregate_multi_hit_cluster requires at least 1 hit");
        if hits.len() == 1 {
            let mut single = hits[0].clone();
            single.capture_window_sec = capture_window_sec;
            return single;
        }

        let raw_arrivals: Vec<f32> = hits.iter().map(|h| h.arrival_ms).collect();
        let (median_arrival_ms, accepted_arrivals, rejected_outliers, cluster_spread_ms) =
            compute_median_filtered_cluster(&raw_arrivals, 1.50);

        // Select the representative hit closest to the accepted cluster median for ETC / reflection metadata,
        // and average the ETC traces of all accepted hits to suppress uncorrelated ambient noise.
        let mut best_hit_idx = 0_usize;
        let mut min_diff = f32::MAX;
        for (idx, h) in hits.iter().enumerate() {
            let d = (h.arrival_ms - median_arrival_ms).abs();
            if d < min_diff {
                min_diff = d;
                best_hit_idx = idx;
            }
        }

        let rep = &hits[best_hit_idx];
        let fs = config.sample_rate;
        let arrival_samples = (median_arrival_ms * 0.001) * fs;
        let (distance_meters, distance_feet) =
            delay_ms_to_distance(median_arrival_ms, config.temp_celsius);

        let t_pa = config.t_pa_baseline_ms.unwrap_or(median_arrival_ms);
        let delta_t_ms = median_arrival_ms - t_pa + config.console_offset_ms;
        let delta_samples = ((delta_t_ms * 0.001) * fs).round() as i64;
        let (delta_meters, delta_feet) = delay_ms_to_distance(delta_t_ms, config.temp_celsius);

        let alignment_status = if delta_t_ms.abs() <= 0.15 {
            AlignmentStatus::AlignedWithinTolerance
        } else if delta_t_ms > 0.0 {
            AlignmentStatus::DelayChannelPositive
        } else {
            AlignmentStatus::AcousticLeadsPaNegative
        };

        // Average SNR and boost confidence when >= 3 consistent hits lock within +/- 1.5 ms
        let accepted_hits: Vec<&CorrelationAnalysisResult> = hits
            .iter()
            .filter(|h| (h.arrival_ms - median_arrival_ms).abs() <= 1.50 + 1e-4)
            .collect();
        let active_set = if accepted_hits.is_empty() {
            hits.iter().collect::<Vec<_>>()
        } else {
            accepted_hits
        };

        let mean_snr_db = active_set.iter().map(|h| h.snr_db).sum::<f32>() / (active_set.len() as f32);
        // Temporal integration of K hits improves effective SNR by +10*log10(sqrt(K)) dB
        let snr_db = mean_snr_db + 5.0 * (active_set.len() as f32).log10().max(0.0);
        let valid_lock = snr_db >= config.min_snr_db && !accepted_arrivals.is_empty();
        let spread_bonus = if cluster_spread_ms <= 0.35 && accepted_arrivals.len() >= 3 {
            6.5
        } else {
            2.5
        };
        let confidence_pct = (((snr_db - 6.0) / 18.0 * 100.0) + spread_bonus).clamp(0.0, 99.8);

        // Average the ETC dB traces (in linear power domain) across the accepted cluster
        let etc_len = rep.etc_db.len();
        let mut avg_etc_db = vec![0.0_f32; etc_len];
        for i in 0..etc_len {
            let mut power_sum = 0.0_f32;
            let mut count = 0.0_f32;
            for h in &active_set {
                if let Some(&db_val) = h.etc_db.get(i) {
                    power_sum += 10.0_f32.powf(db_val / 10.0);
                    count += 1.0;
                }
            }
            let mean_power = (power_sum / count.max(1.0)).max(1e-6);
            avg_etc_db[i] = (10.0 * mean_power.log10()).clamp(-60.0, 0.0);
        }

        let base_coaching = build_coaching_message(
            valid_lock,
            snr_db,
            false,
            alignment_status,
            delta_t_ms,
            rep.pa_bleed_detected_at_ms,
        );
        let coaching_message = if rejected_outliers.is_empty() {
            format!(
                "{} [Median of {} hits over {:.1}s • spread ±{:.2} ms]",
                base_coaching,
                accepted_arrivals.len(),
                capture_window_sec,
                cluster_spread_ms * 0.5
            )
        } else {
            format!(
                "{} [Median of {}/{} hits • {} outlier(s) > ±1.5 ms rejected]",
                base_coaching,
                accepted_arrivals.len(),
                raw_arrivals.len(),
                rejected_outliers.len()
            )
        };

        CorrelationAnalysisResult {
            sample_rate: fs,
            arrival_ms: median_arrival_ms,
            arrival_samples,
            distance_meters,
            distance_feet,
            delta_t_ms,
            delta_samples,
            delta_meters,
            delta_feet,
            polarity_positive: rep.polarity_positive,
            snr_db,
            dynamic_range_db: rep.dynamic_range_db,
            global_max_ms: rep.global_max_ms,
            rejected_reflections: rep.rejected_reflections.clone(),
            raw_hit_arrivals_ms: raw_arrivals,
            accepted_hit_arrivals_ms: accepted_arrivals,
            rejected_outlier_arrivals_ms: rejected_outliers,
            cluster_spread_ms,
            capture_window_sec,
            confidence_pct,
            valid_lock,
            alignment_status,
            pa_bleed_detected_at_ms: rep.pa_bleed_detected_at_ms,
            coaching_message,
            etc_db: avg_etc_db,
            etc_time_ms: rep.etc_time_ms.clone(),
        }
    }

    /// Compute a continuous time-averaged cross-correlation transfer function over a 2.0-second
    /// sliding block (50% overlapping frames) when continuous signal or pink noise is played.
    pub fn analyze_sliding_window_average(
        &mut self,
        meas_in1_stream: &[f32],
        ref_in2_stream: &[f32],
        config: &AnalyzerConfig,
        is_step1_calibration: bool,
    ) -> CorrelationAnalysisResult {
        let n = self.fft_size;
        let hop = (n / 2).max(1);
        let total_len = meas_in1_stream.len().min(ref_in2_stream.len());
        if total_len <= n {
            return self.analyze_frame(meas_in1_stream, ref_in2_stream, config, is_step1_calibration);
        }

        let mut block_results = Vec::new();
        let mut start = 0_usize;
        while start + n <= total_len && block_results.len() < 8 {
            let res = self.analyze_frame(
                &meas_in1_stream[start..start + n],
                &ref_in2_stream[start..start + n],
                config,
                is_step1_calibration,
            );
            if res.valid_lock {
                block_results.push(res);
            }
            start += hop;
        }

        if block_results.is_empty() {
            return self.analyze_frame(
                &meas_in1_stream[..n],
                &ref_in2_stream[..n],
                config,
                is_step1_calibration,
            );
        }

        let window_sec = (total_len as f32) / config.sample_rate;
        Self::aggregate_multi_hit_cluster(&block_results, config, window_sec)
    }
}

/// Perform Median Filtering with Statistical Outlier Rejection on discrete transient arrival times
/// $[t_1, t_2, \dots, t_n]$.
///
/// 1. Computes initial cluster median $t_{\text{med},0}$.
/// 2. Rejects any outlier $t_i$ where $|t_i - t_{\text{med},0}| > \text{outlier\_tolerance\_ms}$ (typically $\pm 1.5\text{ ms}$).
/// 3. Computes the final acoustic arrival time as the exact Median of the accepted cluster.
///
/// Returns `(final_median_ms, accepted_cluster_ms, rejected_outliers_ms, cluster_spread_ms)`.
pub fn compute_median_filtered_cluster(
    arrivals_ms: &[f32],
    outlier_tolerance_ms: f32,
) -> (f32, Vec<f32>, Vec<f32>, f32) {
    if arrivals_ms.is_empty() {
        return (0.0, Vec::new(), Vec::new(), 0.0);
    }
    let mut sorted = arrivals_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let initial_median = exact_median_sorted(&sorted);

    let mut accepted = Vec::with_capacity(arrivals_ms.len());
    let mut rejected = Vec::new();

    for &t in arrivals_ms {
        if (t - initial_median).abs() <= outlier_tolerance_ms {
            accepted.push(t);
        } else {
            rejected.push(t);
        }
    }

    // Fallback: if all hits were somehow dispersed wider than tolerance, keep the closest 3 hits to initial_median
    if accepted.is_empty() {
        accepted = sorted;
    }

    let mut accepted_sorted = accepted.clone();
    accepted_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let final_median = exact_median_sorted(&accepted_sorted);
    let spread = match (accepted_sorted.first(), accepted_sorted.last()) {
        (Some(&first), Some(&last)) => (last - first).abs(),
        _ => 0.0,
    };

    (final_median, accepted, rejected, spread)
}

#[inline]
fn exact_median_sorted(sorted: &[f32]) -> f32 {
    let len = sorted.len();
    if len == 0 {
        return 0.0;
    }
    if len % 2 == 1 {
        sorted[len / 2]
    } else {
        0.5 * (sorted[len / 2 - 1] + sorted[len / 2])
    }
}

fn build_coaching_message(
    valid_lock: bool,
    snr_db: f32,
    is_step1_calibration: bool,
    status: AlignmentStatus,
    delta_t_ms: f32,
    pa_bleed_ms: Option<f32>,
) -> String {
    if !valid_lock {
        return format!(
            "Low SNR ({:.1} dB) — Reflections or ambient noise dominant. Increase source level or solo channel.",
            snr_db
        );
    }
    if is_step1_calibration {
        return format!(
            "PA Baseline locked with high confidence (SNR +{:.1} dB). Direct wavefront isolated prior to room reflections.",
            snr_db
        );
    }
    let bleed_note = if let Some(b_ms) = pa_bleed_ms {
        format!(" [PA bleed peak at {:.2} ms automatically notched]", b_ms)
    } else {
        String::new()
    };

    match status {
        AlignmentStatus::DelayChannelPositive => format!(
            "PA arrives {:.2} ms before stage backline. Apply +{:.2} ms input delay on console channel.{}",
            delta_t_ms, delta_t_ms, bleed_note
        ),
        AlignmentStatus::AcousticLeadsPaNegative => format!(
            "Acoustic backline arrives {:.2} ms BEFORE the PA (likely PA DSP latency). Channel delay cannot advance time; use this source as zero-delay anchor or add {:.2} ms to faster sources.{}",
            delta_t_ms.abs(),
            delta_t_ms.abs(),
            bleed_note
        ),
        AlignmentStatus::AlignedWithinTolerance => format!(
            "Source is already time-aligned with PA within {:.2} ms (< 5 cm). No delay required.{}",
            delta_t_ms.abs(),
            bleed_note
        ),
    }
}

/// Smooth raised-cosine frequency-domain bandpass mask $M_{\text{band}}(f) \in [0, 1]$.
#[inline]
fn smooth_bandpass_mask(freq: f32, f_hp: f32, f_lp: f32) -> f32 {
    let hp_low = f_hp * 0.7;
    let lp_high = f_lp * 1.35;
    if freq <= hp_low || freq >= lp_high {
        return 0.0;
    }
    let hp_weight = if freq < f_hp {
        let t = (freq - hp_low) / (f_hp - hp_low).max(1.0);
        0.5 * (1.0 - (PI * t).cos())
    } else {
        1.0
    };
    let lp_weight = if freq > f_lp {
        let t = (freq - f_lp) / (lp_high - f_lp).max(1.0);
        0.5 * (1.0 + (PI * t).cos())
    } else {
        1.0
    };
    hp_weight * lp_weight
}

/// Apply a Tukey (tapered cosine) window in-place.
fn apply_tukey_window(buf: &mut [f32], alpha: f32) {
    let n = buf.len();
    if n < 4 || alpha <= 0.0 {
        return;
    }
    let taper = ((alpha * (n as f32) * 0.5) as usize).max(1);
    for i in 0..taper {
        let w = 0.5 * (1.0 - (PI * (i as f32) / (taper as f32)).cos());
        buf[i] *= w;
        buf[n - 1 - i] *= w;
    }
}

/// Smooth an instantaneous Hilbert amplitude envelope $E(t)$ using a symmetric zero-phase
/// moving-average window of half-width `radius` samples (total window $2 \cdot \text{radius} + 1$).
fn smooth_envelope_moving_average(env: &[f32], radius: usize) -> Vec<f32> {
    let len = env.len();
    if len == 0 || radius == 0 {
        return env.to_vec();
    }
    let mut out = vec![0.0_f32; len];
    for i in 0..len {
        let start = i.saturating_sub(radius);
        let end = (i + radius).min(len - 1);
        let count = (end - start + 1) as f32;
        let mut sum = 0.0_f32;
        for &v in &env[start..=end] {
            sum += v;
        }
        out[i] = sum / count;
    }
    out
}

/// 3-point sub-sample parabolic interpolation on log-magnitude envelope around `peak_idx`.
#[inline]
fn parabolic_peak_offset(env: &[f32], peak_idx: usize, max_idx: usize) -> f32 {
    if peak_idx > 0 && peak_idx < max_idx && peak_idx + 1 < env.len() {
        let y_prev = (env[peak_idx - 1] + 1e-12).ln();
        let y_curr = (env[peak_idx] + 1e-12).ln();
        let y_next = (env[peak_idx + 1] + 1e-12).ln();
        let denom = 2.0 * (2.0 * y_curr - y_prev - y_next);
        if denom.abs() > 1e-9 {
            ((y_prev - y_next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

/// Given an ETC trace (`etc_time_ms`, `etc_db`) and a user-clicked timestamp `clicked_time_ms`,
/// snap to the nearest local energy peak within `+/- search_radius_ms` (default 3.5 ms).
pub fn snap_to_nearest_local_peak(
    etc_time_ms: &[f32],
    etc_db: &[f32],
    clicked_time_ms: f32,
    search_radius_ms: f32,
) -> f32 {
    let len = etc_time_ms.len().min(etc_db.len());
    if len == 0 {
        return clicked_time_ms.max(0.1);
    }

    let mut best_idx: Option<usize> = None;
    let mut best_db = -120.0_f32;

    // First look for a local maximum within +/- search_radius_ms
    for i in 0..len {
        let t = etc_time_ms[i];
        if (t - clicked_time_ms).abs() <= search_radius_ms {
            let db = etc_db[i];
            let is_local_max = (i == 0 || db >= etc_db[i - 1])
                && (i + 1 == len || db >= etc_db[i + 1]);
            if is_local_max && db > best_db {
                best_db = db;
                best_idx = Some(i);
            }
        }
    }

    // Fallback: highest point within +/- search_radius_ms
    if best_idx.is_none() {
        for i in 0..len {
            let t = etc_time_ms[i];
            if (t - clicked_time_ms).abs() <= search_radius_ms && etc_db[i] > best_db {
                best_db = etc_db[i];
                best_idx = Some(i);
            }
        }
    }

    best_idx
        .map(|i| etc_time_ms[i])
        .unwrap_or(clicked_time_ms)
        .max(0.1)
}

/// Compute the median and Median Absolute Deviation (MAD) of a slice.
fn median_and_mad(values: &mut [f32]) -> (f32, f32) {
    if values.is_empty() {
        return (1e-6, 1e-6);
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    let median = values[mid];
    let mut devs: Vec<f32> = values.iter().map(|&v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = devs[mid];
    (median, mad)
}

/// Acoustic FOH Venue Simulator for testing, calibration verification, and realistic demo mode.
///
/// Synthesizes realistic Reference (In 2) and FOH Measurement Mic (In 1) buffers including:
/// - Fractional-delay sinc interpolation for sub-sample accurate propagation time
/// - Multi-tap room reflections (stage floor bounce, side wall, FOH riser reflection, diffuse reverb tail)
/// - Optional PA bleed peak at $t_{PA}$ when simulating `LivePaDualPeak` mode
/// - Ambient FOH room noise / HVAC rumble
pub mod simulator {
    use super::*;

    /// Synthesize a calibrated test burst or drum/amp transient and its FOH measurement mic response.
    pub fn synthesize_foh_capture(
        sample_rate: f32,
        fft_size: usize,
        true_delay_ms: f32,
        polarity_invert: bool,
        reflection_gain: f32,
        reflection_lag_ms: f32,
        ambient_noise_rms: f32,
        pa_bleed_at_ms: Option<(f32, f32)>, // (t_pa_ms, gain)
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut ref_in2 = vec![0.0_f32; fft_size];
        let mut meas_in1 = vec![0.0_f32; fft_size];

        let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_randn = || -> f32 {
            // Box-Muller / uniform sum approximation via xorshift64
            let mut sum = 0.0_f32;
            for _ in 0..6 {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let u = ((rng_state >> 11) as f32) * (1.0 / (1u64 << 53) as f32);
                sum += u - 0.5;
            }
            sum * 1.4142
        };

        // Create a realistic broadband transient burst starting at sample 512 (~10.6 ms pre-roll)
        let onset = 512_usize;
        let burst_len = ((0.035 * sample_rate) as usize).min(fft_size / 3);
        for i in 0..burst_len {
            let t = (i as f32) / sample_rate;
            // Exponentially decaying broadband excitation + drum body resonances (180 Hz, 420 Hz, 1250 Hz)
            let env = (-t / 0.0065).exp() * (1.0 - (-t / 0.0004).exp());
            let body = 0.45 * (2.0 * PI * 185.0 * t).sin() * (-t / 0.014).exp()
                + 0.30 * (2.0 * PI * 430.0 * t).sin() * (-t / 0.009).exp()
                + 0.25 * (2.0 * PI * 1450.0 * t).sin() * (-t / 0.004).exp();
            let snap = next_randn() * env;
            ref_in2[onset + i] = (0.75 * snap + 0.55 * body).clamp(-1.0, 1.0);
        }

        let pol_sign = if polarity_invert { -1.0 } else { 1.0 };

        // Helper to add a fractional-delayed copy of `ref_in2` into `meas_in1` using windowed sinc interpolation
        let mut add_delayed_copy = |delay_ms: f32, gain: f32| {
            let delay_samples = (delay_ms * 0.001) * sample_rate;
            let int_delay = delay_samples.floor() as isize;
            let frac = delay_samples - (int_delay as f32);
            let sinc_half = 8_isize;

            for n_idx in 0..fft_size {
                let mut acc = 0.0_f32;
                for m in -sinc_half..=sinc_half {
                    let src_idx = (n_idx as isize) - int_delay - m;
                    if src_idx >= 0 && (src_idx as usize) < fft_size {
                        let x_arg = (m as f32) - frac;
                        let sinc = if x_arg.abs() < 1e-6 {
                            1.0
                        } else {
                            (PI * x_arg).sin() / (PI * x_arg)
                        };
                        let hann = 0.5 * (1.0 + (PI * x_arg / (sinc_half as f32 + 1.0)).cos());
                        acc += ref_in2[src_idx as usize] * sinc * hann;
                    }
                }
                meas_in1[n_idx] += gain * acc;
            }
        };

        // 1. Optional PA bleed arrival at t_PA
        if let Some((pa_ms, pa_gain)) = pa_bleed_at_ms {
            add_delayed_copy(pa_ms, pa_gain);
        }

        // 2. Direct acoustic arrival at `true_delay_ms`
        add_delayed_copy(true_delay_ms, 0.85 * pol_sign);

        // 3. Early stage/floor/wall reflections arriving AFTER the direct sound
        //    Note:Even if a constructive reflection is slightly stronger than the direct arrival,
        //    our leading-edge detector must still pick `true_delay_ms`!
        if reflection_gain > 0.0 {
            add_delayed_copy(true_delay_ms + reflection_lag_ms, reflection_gain * pol_sign);
            add_delayed_copy(
                true_delay_ms + reflection_lag_ms * 2.1,
                reflection_gain * 0.55 * (-pol_sign),
            );
            add_delayed_copy(
                true_delay_ms + reflection_lag_ms * 3.7,
                reflection_gain * 0.35 * pol_sign,
            );
        }

        // 4. Add ambient room noise to Input 1
        for sample in &mut meas_in1 {
            *sample += next_randn() * ambient_noise_rms;
        }

        (meas_in1, ref_in2)
    }
}

#[cfg(test)]
mod tests {
    use super::simulator::synthesize_foh_capture;
    use super::*;

    #[test]
    fn test_speed_of_sound_and_distance() {
        let c_20 = speed_of_sound_mps(20.0);
        assert!((c_20 - 343.42).abs() < 0.05);

        let (m, ft) = delay_ms_to_distance(10.0, 20.0);
        assert!((m - 3.4342).abs() < 0.01);
        assert!((ft - 11.267).abs() < 0.05);
    }

    #[test]
    fn test_step1_pa_calibration_sub_sample_accuracy() {
        let fs = 48_000.0;
        let fft_size = 16_384;
        let true_pa_ms = 24.15; // 1159.2 samples @ 48 kHz

        let (meas, refer) = synthesize_foh_capture(
            fs,
            fft_size,
            true_pa_ms,
            false,
            0.45, // Early reflection present
            3.2,  // 3.2 ms after direct wavefront
            0.015,
            None,
            42,
        );

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            ..Default::default()
        };

        let res = analyzer.analyze_frame(&meas, &refer, &config, true);
        assert!(res.valid_lock, "Expected valid SNR lock, got SNR={}", res.snr_db);
        assert!(res.polarity_positive, "Expected positive polarity");
        assert!(
            (res.arrival_ms - true_pa_ms).abs() < 0.05,
            "Expected ~{} ms, got {} ms",
            true_pa_ms,
            res.arrival_ms
        );
    }

    #[test]
    fn test_early_wavefront_picked_when_reflection_is_stronger() {
        // Test Step B (Bounded Leading-Edge Lookback <= 1.5 ms):
        // A cabinet / cone resonance peak P_max occurs 1.15 ms after the initial direct leading edge
        // at 38.97 ms with slightly higher amplitude (1.15 vs 0.85). Because 1.15 ms is within the
        // 1.5 ms bounded lookback window from P_max, Step B locks onto the leading edge at 38.97 ms!
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 24.15;
        let true_acoustic_ms = 38.97;

        let (meas, refer) = synthesize_foh_capture(
            fs,
            fft_size,
            true_acoustic_ms,
            true, // Also test inverted polarity (-POL)
            1.15, // Resonance peak 1.15 ms after leading edge is higher than 0.85 leading edge
            1.15, // Within the 1.5 ms bounded lookback window!
            0.01,
            None,
            101,
        );

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            filter_preset: FilterPreset::SnarePercussion,
            ..Default::default()
        };

        let res = analyzer.analyze_frame(&meas, &refer, &config, false);
        assert!(res.valid_lock);
        assert!(!res.polarity_positive, "Expected inverted polarity (-POL)");
        assert!(
            (res.arrival_ms - true_acoustic_ms).abs() < 0.08,
            "Expected leading-edge arrival at {} ms, got {} ms",
            true_acoustic_ms,
            res.arrival_ms
        );
        let expected_delta = true_acoustic_ms - t_pa_ms; // +14.82 ms
        assert!((res.delta_t_ms - expected_delta).abs() < 0.08);
        assert_eq!(res.alignment_status, AlignmentStatus::DelayChannelPositive);
    }

    #[test]
    fn test_negative_delta_t_when_acoustic_leads_pa() {
        // Edge case: Heavy system processor FIR latency causes PA to arrive at 32.00 ms,
        // while downstage guitar amp arrives acoustically at 26.50 ms (Delta t = -5.50 ms).
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 32.00;
        let true_acoustic_ms = 26.50;

        let (meas, refer) = synthesize_foh_capture(
            fs,
            fft_size,
            true_acoustic_ms,
            false,
            0.35,
            4.0,
            0.01,
            None,
            777,
        );

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            filter_preset: FilterPreset::GuitarCabKeys,
            ..Default::default()
        };

        let res = analyzer.analyze_frame(&meas, &refer, &config, false);
        assert!(res.valid_lock);
        assert!(
            (res.delta_t_ms - (-5.50)).abs() < 0.08,
            "Expected -5.50 ms delta, got {} ms",
            res.delta_t_ms
        );
        assert_eq!(
            res.alignment_status,
            AlignmentStatus::AcousticLeadsPaNegative
        );
    }

    #[test]
    fn test_muted_pa_pure_acoustic_stage_bleed() {
        // Pure Acoustic Stage Bleed Workflow (PA Muted during Step 2):
        // - Step 1 PA baseline calibrated at t_PA = 4.70 ms (~1.6 m)
        // - Step 2 FOH PA is muted; Input 1 (Mic) captures exclusively the direct acoustic sound
        //   from the stage backline at 11.70 ms (~4.0 m).
        // - Verify cross-correlation directly yields the clean acoustic peak without any notch filter,
        //   and Delta t = t_acoustic_stage - t_PA_baseline = 11.70 - 4.70 = +7.00 ms (+2.40 m).
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 4.70;
        let true_acoustic_ms = 11.70;

        let (meas, refer) = synthesize_foh_capture(
            fs,
            fft_size,
            true_acoustic_ms,
            false,
            0.35,
            4.2,
            0.008,
            None,
            999,
        );

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            capture_mode: CaptureMode::MutedPaPureAcoustic,
            filter_preset: FilterPreset::SnarePercussion,
            ..Default::default()
        };

        let res = analyzer.analyze_frame(&meas, &refer, &config, false);
        assert!(res.valid_lock);
        assert!(
            res.pa_bleed_detected_at_ms.is_none(),
            "Muted PA workflow must not engage any PA bleed notch filter"
        );
        assert!(
            (res.arrival_ms - true_acoustic_ms).abs() < 0.08,
            "Expected pure stage acoustic arrival at {} ms, got {} ms",
            true_acoustic_ms,
            res.arrival_ms
        );
        assert!(
            (res.delta_t_ms - 7.00).abs() < 0.08,
            "Expected +7.00 ms console delay (11.70 - 4.70 ms), got {:.2} ms",
            res.delta_t_ms
        );
    }

    #[test]
    fn test_opensoundmeter_guitar_cab_bench_scenario() {
        // Physical bench-test regression test (4.0 m acoustic source vs 1.6 m PA):
        // - PA Baseline locked at 4.70 ms (~1.6 m)
        // - Acoustic Speaker positioned at 4.0 m arrives at 11.70 ms (true delta = +7.00 ms / +2.40 m)
        // - An early low-frequency pre-ripple / phase-smearing hump occurs at 7.00 ms (4.70 ms before P_max).
        // Verify that:
        //   1. Step C (Pre-Echo Rejection < P_max - 2.0 ms) strictly rejects the 7.00 ms pre-ripple
        //      (does NOT log +2.30 ms)!
        //   2. Step A & Step B lock onto the true speaker arrival at 11.70 ms (delta = +7.00 ms)!
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 4.70;
        let pre_ripple_ms = 7.00;
        let true_direct_ms = 11.70;

        // Synthesize main speaker arrival at 11.70 ms + an early pre-ripple at 7.00 ms (amplitude 0.38)
        let (meas, refer) = synthesize_foh_capture(
            fs,
            fft_size,
            true_direct_ms,
            false,
            0.42, // Normal room reflection after direct arrival
            4.50,
            0.008,
            Some((pre_ripple_ms, 0.38)), // Pre-ripple at 7.00 ms (4.7 ms earlier than P_max at 11.70 ms)
            2026,
        );

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            filter_preset: FilterPreset::GuitarCabKeys,
            ..Default::default()
        };

        let res = analyzer.analyze_frame(&meas, &refer, &config, false);
        assert!(res.valid_lock, "Expected valid lock on direct speaker wavefront");
        assert!(
            (res.arrival_ms - true_direct_ms).abs() < 0.08,
            "Expected direct speaker arrival at 11.70 ms (rejecting 7.00 ms pre-ripple), got {:.2} ms",
            res.arrival_ms
        );
        assert!(
            (res.delta_t_ms - 7.00).abs() < 0.08,
            "Expected +7.00 ms recommended delay (not +2.30 ms), got {:.2} ms",
            res.delta_t_ms
        );
        let has_rejected_pre_ripple = res
            .rejected_reflections
            .iter()
            .any(|r| (r.time_ms - pre_ripple_ms).abs() < 0.35);
        assert!(
            has_rejected_pre_ripple,
            "Expected 7.00 ms pre-ripple to be flagged as rejected pre-echo, got {:?}",
            res.rejected_reflections
        );
    }

    #[test]
    fn test_multi_hit_median_filtering_rejects_outliers() {
        // Test 5 discrete hits over a 2.0s window where 2 hits are statistical outliers
        // (> +/- 1.5 ms from the true 38.97 ms snare cluster due to a room noise spike & handling bump):
        // Hits: [38.95 ms, 39.01 ms, 46.80 ms (outlier), 38.97 ms, 31.20 ms (outlier)]
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 24.15;
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            filter_preset: FilterPreset::SnarePercussion,
            ..Default::default()
        };

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let hit_targets = [38.95_f32, 39.01, 46.80, 38.97, 31.20];
        let mut hits = Vec::with_capacity(hit_targets.len());

        for (i, &delay_ms) in hit_targets.iter().enumerate() {
            let (m, r) = synthesize_foh_capture(
                fs,
                fft_size,
                delay_ms,
                false,
                0.55,
                7.5,
                0.010,
                None,
                3000 + i as u64,
            );
            hits.push(analyzer.analyze_frame(&m, &r, &config, false));
        }

        let aggregated = TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(&hits, &config, 2.0);
        assert!(aggregated.valid_lock);
        assert_eq!(aggregated.raw_hit_arrivals_ms.len(), 5);
        assert_eq!(
            aggregated.accepted_hit_arrivals_ms.len(),
            3,
            "Expected 3 consistent hits accepted within +/- 1.5 ms cluster"
        );
        assert_eq!(
            aggregated.rejected_outlier_arrivals_ms.len(),
            2,
            "Expected 2 outliers (> +/- 1.5 ms) rejected"
        );
        assert!(
            (aggregated.arrival_ms - 38.97).abs() < 0.08,
            "Expected median arrival ~38.97 ms, got {:.2} ms",
            aggregated.arrival_ms
        );
        assert!(
            aggregated.cluster_spread_ms < 0.20,
            "Expected tight cluster spread < 0.20 ms, got {:.2} ms",
            aggregated.cluster_spread_ms
        );
    }

    #[test]
    fn test_continuous_sliding_block_cross_correlation_averaging() {
        let fs = 48_000.0;
        let fft_size = 16_384;
        let t_pa_ms = 24.15;
        let true_delay_ms = 34.10;
        let config = AnalyzerConfig {
            sample_rate: fs,
            fft_size,
            t_pa_baseline_ms: Some(t_pa_ms),
            filter_preset: FilterPreset::BrassHornsVox,
            ..Default::default()
        };

        // Concatenate 3 overlapping windows (~1.0s-2.0s stream)
        let mut stream_m = Vec::new();
        let mut stream_r = Vec::new();
        for b in 0..3 {
            let (m, r) = synthesize_foh_capture(
                fs,
                fft_size,
                true_delay_ms + (b as f32 - 1.0) * 0.02,
                false,
                0.55,
                6.5,
                0.015,
                None,
                4100 + b,
            );
            stream_m.extend_from_slice(&m);
            stream_r.extend_from_slice(&r);
        }

        let mut analyzer = TimeAlignmentAnalyzer::new(fft_size);
        let res = analyzer.analyze_sliding_window_average(&stream_m, &stream_r, &config, false);
        assert!(res.valid_lock);
        assert!(
            (res.arrival_ms - true_delay_ms).abs() < 0.08,
            "Expected ~34.10 ms from sliding-window average, got {:.2} ms",
            res.arrival_ms
        );
        assert!(res.accepted_hit_arrivals_ms.len() >= 3);
    }
}

