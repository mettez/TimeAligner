//! TimeAligner Real-Time Audio I/O & Lock-Free DSP Coordinator
//!
//! Uses `cpal` (CoreAudio on macOS/iOS, WASAPI/ASIO on Windows), lock-free atomic
//! meter registers (`AtomicU32` / `AtomicBool`), and `rtrb` lock-free SPSC ring buffers
//! so that the real-time audio callback performs zero heap allocations or mutex locks.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use dsp_core::{
    simulator::synthesize_foh_capture, AnalyzerConfig, CaptureMode, CorrelationAnalysisResult,
    FilterPreset, TimeAlignmentAnalyzer, TransientOnsetDetector,
};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc, Mutex,
};

/// Information about an available audio input/output device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub max_input_channels: u16,
    pub default_sample_rate: u32,
    pub is_default: bool,
}

/// Real-time True Peak & 90 ms Sliding-Window RMS level meters for Input 1 (FOH Mic) and Input 2 (Console Ref).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct InputLevelMeters {
    /// True Peak level in dBFS (max(|x[n]|)) for Input 1 (FOH Mic)
    pub in1_meas_dbfs: f32,
    /// True Peak level in dBFS (max(|x[n]|)) for Input 2 (Console Ref)
    pub in2_ref_dbfs: f32,
    /// 90 ms sliding-window RMS level in dBFS for Input 1 (FOH Mic)
    pub in1_rms_dbfs: f32,
    /// 90 ms sliding-window RMS level in dBFS for Input 2 (Console Ref)
    pub in2_rms_dbfs: f32,
    /// Latching converter clip indicator (>= -0.5 dBFS) for Input 1
    pub in1_clipping: bool,
    /// Latching converter clip indicator (>= -0.5 dBFS) for Input 2
    pub in2_clipping: bool,
    pub sample_rate: u32,
    pub hardware_active: bool,
    pub trigger_armed: bool,
    pub callback_count: u32,
}

impl Default for InputLevelMeters {
    fn default() -> Self {
        Self {
            in1_meas_dbfs: -60.0,
            in2_ref_dbfs: -60.0,
            in1_rms_dbfs: -60.0,
            in2_rms_dbfs: -60.0,
            in1_clipping: false,
            in2_clipping: false,
            sample_rate: 48_000,
            hardware_active: false,
            trigger_armed: true,
            callback_count: 0,
        }
    }
}

/// Lock-free atomic meter bank written directly inside the real-time CoreAudio / ASIO callback
/// and read at 60 FPS by the UI without any mutex locks.
pub struct AtomicMeterBank {
    /// Maximum linear sample peak max(|x[n]|) on In 1 accumulated since last UI frame read
    pub in1_peak_max_linear: AtomicU32,
    /// Latest callback block linear peak on In 1
    pub in1_block_peak_linear: AtomicU32,
    /// Maximum linear sample peak max(|x[n]|) on In 2 accumulated since last UI frame read
    pub in2_peak_max_linear: AtomicU32,
    /// Latest callback block linear peak on In 2
    pub in2_block_peak_linear: AtomicU32,
    /// 90 ms sliding-window RMS in dBFS on In 1
    pub in1_rms_dbfs: AtomicU32,
    /// 90 ms sliding-window RMS in dBFS on In 2
    pub in2_rms_dbfs: AtomicU32,
    /// Latching -0.5 dBFS clip indicator on In 1
    pub in1_clip_latched: AtomicBool,
    /// Latching -0.5 dBFS clip indicator on In 2
    pub in2_clip_latched: AtomicBool,
    /// Selected 0-based hardware input channel index for Measurement Mic (default: 0 -> Ch 1)
    pub meas_channel_idx: AtomicU32,
    /// Selected 0-based hardware input channel index for Console Solo Ref (default: 1 -> Ch 2)
    pub ref_channel_idx: AtomicU32,
    /// Total input channels available on the active audio device (e.g. 32 for Dante Virtual Soundcard)
    pub active_max_input_channels: AtomicU32,
    pub sample_rate: AtomicU32,
    pub hardware_active: AtomicBool,
    /// Counts audio callbacks received on the active stream (diagnostic heartbeat)
    pub callback_count: AtomicU32,
    /// Monotonically incremented stream generation ID to cleanly terminate previous device threads
    pub stream_generation: AtomicU32,
}

impl Default for AtomicMeterBank {
    fn default() -> Self {
        Self {
            in1_peak_max_linear: AtomicU32::new(0.0_f32.to_bits()),
            in1_block_peak_linear: AtomicU32::new(0.0_f32.to_bits()),
            in2_peak_max_linear: AtomicU32::new(0.0_f32.to_bits()),
            in2_block_peak_linear: AtomicU32::new(0.0_f32.to_bits()),
            in1_rms_dbfs: AtomicU32::new((-60.0_f32).to_bits()),
            in2_rms_dbfs: AtomicU32::new((-60.0_f32).to_bits()),
            in1_clip_latched: AtomicBool::new(false),
            in2_clip_latched: AtomicBool::new(false),
            meas_channel_idx: AtomicU32::new(0),
            ref_channel_idx: AtomicU32::new(1),
            active_max_input_channels: AtomicU32::new(2),
            sample_rate: AtomicU32::new(48_000),
            hardware_active: AtomicBool::new(false),
            callback_count: AtomicU32::new(0),
            stream_generation: AtomicU32::new(0),
        }
    }
}

#[inline]
fn atomic_store_f32(target: &AtomicU32, val: f32) {
    target.store(val.to_bits(), Ordering::Relaxed);
}

#[inline]
fn atomic_load_f32(target: &AtomicU32) -> f32 {
    f32::from_bits(target.load(Ordering::Relaxed))
}

/// Lock-free atomic maximum for non-negative `f32` values (`|x[n]| >= 0.0`).
#[inline]
fn atomic_max_f32(target: &AtomicU32, val: f32) {
    let mut current_bits = target.load(Ordering::Relaxed);
    loop {
        let current_val = f32::from_bits(current_bits);
        if val <= current_val {
            break;
        }
        match target.compare_exchange_weak(
            current_bits,
            val.to_bits(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual_bits) => current_bits = actual_bits,
        }
    }
}

/// Saved channel alignment reading in the FOH Channel Log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelLogEntry {
    pub id: String,
    pub channel_number: String,
    pub label: String,
    pub filter_preset: FilterPreset,
    pub capture_mode: CaptureMode,
    /// Raw acoustic arrival time ($t_{Acoustic}$) in ms
    pub t_acoustic_ms: f32,
    /// PA baseline time ($t_{PA}$) active when captured
    pub t_pa_ms: f32,
    /// Recommended channel delay $\Delta t = t_{Acoustic} - t_{PA}$ in ms
    pub delta_t_ms: f32,
    /// Distance equivalent in meters
    pub distance_meters: f32,
    /// Distance equivalent in feet
    pub distance_feet: f32,
    /// Sample delay count at active sample rate
    pub delta_samples: i64,
    pub sample_rate: f32,
    pub polarity_positive: bool,
    pub snr_db: f32,
    pub confidence_pct: f32,
    pub timestamp: String,
    /// Downsampled ETC trace for instant recall in the UI
    pub etc_db: Vec<f32>,
    pub etc_time_ms: Vec<f32>,
}

/// Enumerate available audio input devices on the host OS, plus built-in
/// "Virtual FOH Acoustic Simulator (48 kHz / 96 kHz)" devices for bench testing.
pub fn list_input_devices() -> Vec<AudioDeviceInfo> {
    let mut devices = Vec::new();

    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();

    if let Ok(input_devices) = host.input_devices() {
        for dev in input_devices {
            if let Ok(name) = dev.name() {
                let (ch, sr) = dev
                    .default_input_config()
                    .map(|cfg| (cfg.channels(), cfg.sample_rate().0))
                    .or_else(|_| {
                        dev.supported_input_configs().and_then(|configs| {
                            configs
                                .max_by_key(|c| c.channels())
                                .map(|c| (c.channels(), c.max_sample_rate().0))
                                .ok_or(cpal::SupportedStreamConfigsError::InvalidArgument)
                        })
                    })
                    .unwrap_or((2, 48_000));
                if ch >= 1 {
                    devices.push(AudioDeviceInfo {
                        id: format!("hw:{}", name),
                        name: format!("{} ({} ch @ {} Hz)", name, ch, sr),
                        max_input_channels: ch,
                        default_sample_rate: sr,
                        is_default: name == default_name,
                    });
                }
            }
        }
    }

    let has_hw_default = devices.iter().any(|d| d.is_default);

    devices.push(AudioDeviceInfo {
        id: "sim_48k".to_string(),
        name: "Virtual FOH Stage & PA Simulator (48.0 kHz)".to_string(),
        max_input_channels: 2,
        default_sample_rate: 48_000,
        is_default: !has_hw_default,
    });
    devices.push(AudioDeviceInfo {
        id: "sim_96k".to_string(),
        name: "Virtual FOH Stage & PA Simulator (96.0 kHz)".to_string(),
        max_input_channels: 2,
        default_sample_rate: 96_000,
        is_default: false,
    });

    devices
}

/// Thread-safe application state coordinating the lock-free atomic meter bank,
/// live ring buffer, DSP analyzer, and FOH Channel Log.
pub struct EngineController {
    pub config: Mutex<AnalyzerConfig>,
    pub atomic_meters: AtomicMeterBank,
    pub latest_pa_result: Mutex<Option<CorrelationAnalysisResult>>,
    pub latest_backline_result: Mutex<Option<CorrelationAnalysisResult>>,
    pub channel_log: Mutex<Vec<ChannelLogEntry>>,
    pub active_device_id: Mutex<String>,
    /// Last CoreAudio / ASIO stream error message (None when streaming normally)
    pub audio_error: Mutex<Option<String>>,
    /// Recent dual-channel history buffer `[meas_in1, ref_in2]` maintained by the audio worker
    pub rolling_meas_in1: Mutex<Vec<f32>>,
    pub rolling_ref_in2: Mutex<Vec<f32>>,
    pub trigger_armed: AtomicBool,
    pub trigger_threshold_dbfs: Mutex<f32>,
    pub avg_hit_target: AtomicU32,
    pub current_hit_history: Mutex<Vec<CorrelationAnalysisResult>>,
    pub sim_counter: AtomicU32,
}

impl EngineController {
    pub fn new() -> Arc<Self> {
        let initial_config = AnalyzerConfig::default();

        // Pre-populate realistic default Channel Log entries against a 24.1 ms PA reference,
        // while keeping `t_pa_baseline_ms = None` on initial launch so the app starts cleanly
        // in State A ("PA Calibration Required") as required by the FOH state machine.
        let mut log_cfg = initial_config.clone();
        log_cfg.t_pa_baseline_ms = Some(24.15);
        let mut analyzer = TimeAlignmentAnalyzer::new(log_cfg.fft_size);

        let mut initial_hits = Vec::with_capacity(4);
        let mut snare_meas = Vec::new();
        let mut snare_ref = Vec::new();
        for (h_idx, offset_ms) in [-0.03_f32, 0.0, 4.25, 0.02].iter().enumerate() {
            let (m, r) = synthesize_foh_capture(
                log_cfg.sample_rate,
                log_cfg.fft_size,
                38.97 + offset_ms,
                false,
                0.52,
                7.5,
                0.012,
                None,
                200 + h_idx as u64,
            );
            if h_idx == 1 {
                snare_meas = m.clone();
                snare_ref = r.clone();
            }
            initial_hits.push(analyzer.analyze_frame(&m, &r, &log_cfg, false));
        }
        let snare_res =
            TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(&initial_hits, &log_cfg, 2.0);
        let default_log = Self::build_default_channel_log(&mut analyzer, &log_cfg);

        // Select default hardware input device on startup if available, otherwise sim_48k
        let devices = list_input_devices();
        let initial_device = devices
            .iter()
            .find(|d| d.is_default && d.id.starts_with("hw:"))
            .or_else(|| devices.iter().find(|d| d.id.starts_with("hw:")));
        let initial_device_id = initial_device
            .map(|d| d.id.clone())
            .unwrap_or_else(|| "sim_48k".to_string());
        let initial_max_ch = initial_device
            .map(|d| d.max_input_channels.max(1) as u32)
            .unwrap_or(2);

        let atomic_meters = AtomicMeterBank::default();
        atomic_meters
            .active_max_input_channels
            .store(initial_max_ch, Ordering::Relaxed);
        atomic_meters
            .meas_channel_idx
            .store(0, Ordering::Relaxed);
        atomic_meters.ref_channel_idx.store(
            if initial_max_ch >= 2 { 1 } else { 0 },
            Ordering::Relaxed,
        );

        let controller = Arc::new(Self {
            config: Mutex::new(initial_config),
            atomic_meters,
            latest_pa_result: Mutex::new(None),
            latest_backline_result: Mutex::new(Some(snare_res)),
            channel_log: Mutex::new(default_log),
            active_device_id: Mutex::new(initial_device_id.clone()),
            audio_error: Mutex::new(None),
            rolling_meas_in1: Mutex::new(snare_meas),
            rolling_ref_in2: Mutex::new(snare_ref),
            trigger_armed: AtomicBool::new(true),
            trigger_threshold_dbfs: Mutex::new(-36.0),
            avg_hit_target: AtomicU32::new(4),
            current_hit_history: Mutex::new(initial_hits),
            sim_counter: AtomicU32::new(1),
        });

        start_hardware_capture_if_selected(Arc::clone(&controller), &initial_device_id);
        controller
    }

    /// Return the currently selected 1-based input channels `(meas_ch, ref_ch)` and total available input channels.
    pub fn get_input_channel_routing(&self) -> (u16, u16, u16) {
        let max_ch = self
            .atomic_meters
            .active_max_input_channels
            .load(Ordering::Relaxed)
            .max(1) as u16;
        let meas_ch = ((self
            .atomic_meters
            .meas_channel_idx
            .load(Ordering::Relaxed) as u16)
            + 1)
        .min(max_ch);
        let ref_ch = ((self
            .atomic_meters
            .ref_channel_idx
            .load(Ordering::Relaxed) as u16)
            + 1)
        .min(max_ch);
        (meas_ch, ref_ch, max_ch)
    }

    /// Update the active 1-based hardware input channels for Measurement Mic and Console Solo Ref.
    /// Applied lock-free on the very next audio callback block without interrupting the audio stream.
    pub fn set_input_channel_routing(&self, meas_channel_1based: u16, ref_channel_1based: u16) {
        let max_ch = self
            .atomic_meters
            .active_max_input_channels
            .load(Ordering::Relaxed)
            .max(1);
        let meas_idx = (meas_channel_1based.saturating_sub(1) as u32).min(max_ch - 1);
        let ref_idx = (ref_channel_1based.saturating_sub(1) as u32).min(max_ch - 1);

        self.atomic_meters
            .meas_channel_idx
            .store(meas_idx, Ordering::Relaxed);
        self.atomic_meters
            .ref_channel_idx
            .store(ref_idx, Ordering::Relaxed);

        // Reset live meter peak/RMS/clip registers so the newly selected channels read cleanly immediately
        atomic_store_f32(&self.atomic_meters.in1_peak_max_linear, 0.0);
        atomic_store_f32(&self.atomic_meters.in1_block_peak_linear, 0.0);
        atomic_store_f32(&self.atomic_meters.in2_peak_max_linear, 0.0);
        atomic_store_f32(&self.atomic_meters.in2_block_peak_linear, 0.0);
        atomic_store_f32(&self.atomic_meters.in1_rms_dbfs, -60.0);
        atomic_store_f32(&self.atomic_meters.in2_rms_dbfs, -60.0);
        self.atomic_meters
            .in1_clip_latched
            .store(false, Ordering::Relaxed);
        self.atomic_meters
            .in2_clip_latched
            .store(false, Ordering::Relaxed);
    }

    /// Update the known input channel count for the active device and clamp selected channels into valid bounds.
    pub fn sync_channel_count_and_clamp(&self, max_channels: u16) {
        let max_ch = (max_channels.max(1)) as u32;
        self.atomic_meters
            .active_max_input_channels
            .store(max_ch, Ordering::Relaxed);

        let cur_meas = self.atomic_meters.meas_channel_idx.load(Ordering::Relaxed);
        let cur_ref = self.atomic_meters.ref_channel_idx.load(Ordering::Relaxed);

        if cur_meas >= max_ch {
            self.atomic_meters
                .meas_channel_idx
                .store(0, Ordering::Relaxed);
        }
        if cur_ref >= max_ch {
            self.atomic_meters
                .ref_channel_idx
                .store(if max_ch >= 2 { 1 } else { 0 }, Ordering::Relaxed);
        } else if max_ch >= 2 && cur_meas == 0 && cur_ref == 0 {
            // When moving from a mono device (1 ch) to a multi-channel device, restore Ch 1 / Ch 2 default
            self.atomic_meters
                .ref_channel_idx
                .store(1, Ordering::Relaxed);
        }
    }

    /// Read live True Peak & 90 ms Sliding-Window RMS meters directly from lock-free atomics.
    /// When `consume_peak_window` is true (called by the 60 FPS UI loop), atomically swaps
    /// the accumulated sub-frame peak maximum down to the latest block peak so no transient
    /// between animation frames is missed while allowing smooth 300 ms release ballistics.
    pub fn read_live_meters(&self, consume_peak_window: bool) -> InputLevelMeters {
        let block1 = atomic_load_f32(&self.atomic_meters.in1_block_peak_linear);
        let block2 = atomic_load_f32(&self.atomic_meters.in2_block_peak_linear);

        let peak1_lin = if consume_peak_window {
            // Reset accumulated max to current block level and decay block level slightly
            // in case the stream is idle/silent
            let decayed_block1 = block1 * 0.85;
            atomic_store_f32(&self.atomic_meters.in1_block_peak_linear, decayed_block1);
            f32::from_bits(
                self.atomic_meters
                    .in1_peak_max_linear
                    .swap(block1.to_bits(), Ordering::Relaxed),
            )
            .max(block1)
        } else {
            atomic_load_f32(&self.atomic_meters.in1_peak_max_linear).max(block1)
        };

        let peak2_lin = if consume_peak_window {
            let decayed_block2 = block2 * 0.85;
            atomic_store_f32(&self.atomic_meters.in2_block_peak_linear, decayed_block2);
            f32::from_bits(
                self.atomic_meters
                    .in2_peak_max_linear
                    .swap(block2.to_bits(), Ordering::Relaxed),
            )
            .max(block2)
        } else {
            atomic_load_f32(&self.atomic_meters.in2_peak_max_linear).max(block2)
        };

        let in1_meas_dbfs = (20.0 * peak1_lin.max(1e-6).log10()).clamp(-60.0, 0.0);
        let in2_ref_dbfs = (20.0 * peak2_lin.max(1e-6).log10()).clamp(-60.0, 0.0);
        let in1_rms_dbfs = atomic_load_f32(&self.atomic_meters.in1_rms_dbfs).clamp(-60.0, 0.0);
        let in2_rms_dbfs = atomic_load_f32(&self.atomic_meters.in2_rms_dbfs).clamp(-60.0, 0.0);

        InputLevelMeters {
            in1_meas_dbfs,
            in2_ref_dbfs,
            in1_rms_dbfs,
            in2_rms_dbfs,
            in1_clipping: self.atomic_meters.in1_clip_latched.load(Ordering::Relaxed),
            in2_clipping: self.atomic_meters.in2_clip_latched.load(Ordering::Relaxed),
            sample_rate: self.atomic_meters.sample_rate.load(Ordering::Relaxed),
            hardware_active: self.atomic_meters.hardware_active.load(Ordering::Relaxed),
            trigger_armed: self.trigger_armed.load(Ordering::Relaxed),
            callback_count: self.atomic_meters.callback_count.load(Ordering::Relaxed),
        }
    }

    /// Clear latching converter clip indicator (`-0.5 dBFS`) for channel 1, channel 2, or both (0).
    pub fn clear_clip_latch(&self, channel: u8) {
        if channel == 1 || channel == 0 {
            self.atomic_meters
                .in1_clip_latched
                .store(false, Ordering::Relaxed);
        }
        if channel == 2 || channel == 0 {
            self.atomic_meters
                .in2_clip_latched
                .store(false, Ordering::Relaxed);
        }
    }

    /// Push a transient peak into the lock-free atomic meter registers (used when triggering
    /// a simulated impulse in `sim_48k` / `sim_96k` mode).
    pub fn inject_simulator_transient_peak(&self, peak1_dbfs: f32, peak2_dbfs: f32) {
        let lin1 = 10.0_f32.powf(peak1_dbfs / 20.0);
        let lin2 = 10.0_f32.powf(peak2_dbfs / 20.0);
        atomic_max_f32(&self.atomic_meters.in1_peak_max_linear, lin1);
        atomic_max_f32(&self.atomic_meters.in2_peak_max_linear, lin2);
        atomic_store_f32(&self.atomic_meters.in1_block_peak_linear, lin1);
        atomic_store_f32(&self.atomic_meters.in2_block_peak_linear, lin2);
        atomic_store_f32(
            &self.atomic_meters.in1_rms_dbfs,
            (peak1_dbfs - 4.5).max(-60.0),
        );
        atomic_store_f32(
            &self.atomic_meters.in2_rms_dbfs,
            (peak2_dbfs - 4.5).max(-60.0),
        );
        if peak1_dbfs >= -0.5 {
            self.atomic_meters
                .in1_clip_latched
                .store(true, Ordering::Relaxed);
        }
        if peak2_dbfs >= -0.5 {
            self.atomic_meters
                .in2_clip_latched
                .store(true, Ordering::Relaxed);
        }
    }

    fn build_default_channel_log(
        analyzer: &mut TimeAlignmentAnalyzer,
        cfg: &AnalyzerConfig,
    ) -> Vec<ChannelLogEntry> {
        let presets = [
            ("Ch 01", "Kick", FilterPreset::KickBassAmp, 38.40, false, 301),
            ("Ch 02", "Snare", FilterPreset::SnarePercussion, 38.97, false, 302),
            ("Ch 05", "Toms", FilterPreset::SnarePercussion, 38.80, false, 303),
            ("Ch 09", "Bass Cab", FilterPreset::KickBassAmp, 40.12, true, 304),
            ("Ch 11", "Gtr Cab", FilterPreset::GuitarCabKeys, 19.95, false, 305),
            ("Ch 14", "Brass", FilterPreset::BrassHornsVox, 34.10, false, 306),
        ];

        let mut entries = Vec::with_capacity(presets.len());
        for (idx, (ch, label, preset, true_ms, inv_pol, seed)) in presets.iter().enumerate() {
            let mut item_cfg = cfg.clone();
            item_cfg.filter_preset = *preset;
            let (m, r) = synthesize_foh_capture(
                item_cfg.sample_rate,
                item_cfg.fft_size,
                *true_ms,
                *inv_pol,
                0.45,
                3.6,
                0.012,
                None,
                *seed,
            );
            let res = analyzer.analyze_frame(&m, &r, &item_cfg, false);
            entries.push(ChannelLogEntry {
                id: format!("log_{}", idx + 1),
                channel_number: ch.to_string(),
                label: label.to_string(),
                filter_preset: *preset,
                capture_mode: CaptureMode::MutedPaPureAcoustic,
                t_acoustic_ms: res.arrival_ms,
                t_pa_ms: item_cfg.t_pa_baseline_ms.unwrap_or(24.15),
                delta_t_ms: res.delta_t_ms,
                distance_meters: res.delta_meters,
                distance_feet: res.delta_feet,
                delta_samples: res.delta_samples,
                sample_rate: res.sample_rate,
                polarity_positive: res.polarity_positive,
                snr_db: res.snr_db,
                confidence_pct: res.confidence_pct,
                timestamp: "Soundcheck Baseline".to_string(),
                etc_db: res.etc_db,
                etc_time_ms: res.etc_time_ms,
            });
        }
        entries
    }

    /// Execute a Step 1 PA Baseline Calibration measurement ($t_{PA}$).
    /// Uses real hardware buffers if a physical interface is streaming, or synthesizes a realistic
    /// FOH PA measurement response when in Simulator mode.
    pub fn trigger_pa_calibration(
        &self,
        sim_pa_delay_ms: Option<f32>,
        sim_invert_polarity: bool,
    ) -> CorrelationAnalysisResult {
        let mut cfg = self.config.lock().unwrap().clone();
        let dev_id = self.active_device_id.lock().unwrap().clone();
        let seed = self.sim_counter.fetch_add(1, Ordering::Relaxed) as u64 + 500;

        let (meas, refer) = if dev_id.starts_with("sim_") {
            self.inject_simulator_transient_peak(-4.2, -2.8);
            let target_ms = sim_pa_delay_ms.unwrap_or(cfg.t_pa_baseline_ms.unwrap_or(24.15));
            synthesize_foh_capture(
                cfg.sample_rate,
                cfg.fft_size,
                target_ms,
                sim_invert_polarity,
                0.44,
                3.5,
                0.011,
                None,
                seed,
            )
        } else {
            let m = self.rolling_meas_in1.lock().unwrap().clone();
            let r = self.rolling_ref_in2.lock().unwrap().clone();
            (m, r)
        };

        let mut analyzer = TimeAlignmentAnalyzer::new(cfg.fft_size);
        let res = analyzer.analyze_frame(&meas, &refer, &cfg, true);

        if res.valid_lock {
            cfg.t_pa_baseline_ms = Some(res.arrival_ms);
            *self.config.lock().unwrap() = cfg.clone();
            self.recalculate_channel_log_with_config(&cfg);
        }

        *self.latest_pa_result.lock().unwrap() = Some(res.clone());
        res
    }

    /// Execute a Step 2 Backline Acoustic Alignment measurement ($t_{Acoustic}$).
    /// Assumes FOH PA is muted (Pure Acoustic Stage Bleed) and implements a 2.0s Multi-Hit
    /// Temporal Integration & Median Averaging buffer (3–5 hits, rejecting statistical outliers
    /// differing by $> \pm 1.5\text{ ms}$ from the cluster).
    pub fn trigger_backline_capture(
        &self,
        sim_acoustic_delay_ms: Option<f32>,
        sim_scenario: Option<String>,
    ) -> CorrelationAnalysisResult {
        let cfg = self.config.lock().unwrap().clone();
        let dev_id = self.active_device_id.lock().unwrap().clone();
        let seed = self.sim_counter.fetch_add(1, Ordering::Relaxed) as u64 + 1000;
        let mut analyzer = TimeAlignmentAnalyzer::new(cfg.fft_size);

        let res = if dev_id.starts_with("sim_") {
            let t_pa = cfg.t_pa_baseline_ms.unwrap_or(24.15);
            let scenario = sim_scenario.as_deref().unwrap_or("standard");

            if scenario == "low_snr_noisy" {
                self.inject_simulator_transient_peak(-34.5, -31.0);
                let target_ms = sim_acoustic_delay_ms.unwrap_or(38.97);
                let (m, r) = synthesize_foh_capture(
                    cfg.sample_rate,
                    cfg.fft_size,
                    target_ms,
                    false,
                    0.60,
                    2.8,
                    0.42, // Heavy crowd/HVAC noise
                    None,
                    seed,
                );
                analyzer.analyze_frame(&m, &r, &cfg, false)
            } else {
                self.inject_simulator_transient_peak(-4.5, -2.3);
                let base_target_ms = if scenario == "negative_delta_acoustic_leads" {
                    sim_acoustic_delay_ms.unwrap_or((t_pa - 5.75).max(8.0))
                } else {
                    sim_acoustic_delay_ms.unwrap_or(38.97)
                };
                let inv_pol = scenario == "inverted_polarity";
                let (refl_gain, refl_lag) = if scenario == "negative_delta_acoustic_leads" {
                    (0.42, 4.1)
                } else {
                    (0.52, 7.5)
                };

                let include_outlier = (seed % 2) == 0;
                let hit_offsets: &[f32] = if include_outlier {
                    &[-0.03, 0.01, 3.95, 0.0] // 3.95 ms is an outlier (> +/- 1.5 ms) -> rejected!
                } else {
                    &[-0.03, 0.0, 0.03, -0.01] // 4 consistent hits
                };

                let mut hits = Vec::with_capacity(hit_offsets.len());
                for (h_idx, &offset_ms) in hit_offsets.iter().enumerate() {
                    let (m, r) = synthesize_foh_capture(
                        cfg.sample_rate,
                        cfg.fft_size,
                        base_target_ms + offset_ms,
                        inv_pol,
                        refl_gain,
                        refl_lag,
                        0.012,
                        None, // Pure acoustic stage bleed (FOH PA Muted)
                        seed + (h_idx as u64) * 17,
                    );
                    hits.push(analyzer.analyze_frame(&m, &r, &cfg, false));
                }

                *self.current_hit_history.lock().unwrap() = hits.clone();
                TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(&hits, &cfg, 2.0)
            }
        } else {
            let hist = self.current_hit_history.lock().unwrap().clone();
            if hist.len() >= 3 {
                TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(&hist, &cfg, 2.0)
            } else {
                let m = self.rolling_meas_in1.lock().unwrap().clone();
                let r = self.rolling_ref_in2.lock().unwrap().clone();
                analyzer.analyze_sliding_window_average(&m, &r, &cfg, false)
            }
        };

        *self.latest_backline_result.lock().unwrap() = Some(res.clone());
        res
    }

    /// Manual Peak Override (Failsafe UX):
    /// Snaps the measurement marker to the nearest local peak around `clicked_time_ms` on the
    /// Impulse Response waveform, and immediately recalculates the primary delay readout and
    /// any matching row in the Console Delay Cheat Sheet log.
    pub fn override_acoustic_peak_at_ms(
        &self,
        clicked_time_ms: f32,
        active_channel_num: Option<&str>,
        active_label: Option<&str>,
    ) -> Option<CorrelationAnalysisResult> {
        let cfg = self.config.lock().unwrap().clone();
        let mut backline_guard = self.latest_backline_result.lock().unwrap();
        let res = backline_guard.as_mut()?;

        let snapped_ms = dsp_core::snap_to_nearest_local_peak(
            &res.etc_time_ms,
            &res.etc_db,
            clicked_time_ms,
            3.5,
        );

        let fs = cfg.sample_rate;
        let t_pa = cfg.t_pa_baseline_ms.unwrap_or(24.15);
        res.arrival_ms = snapped_ms;
        res.arrival_samples = (snapped_ms * 0.001) * fs;
        let (am, aft) = dsp_core::delay_ms_to_distance(snapped_ms, cfg.temp_celsius);
        res.distance_meters = am;
        res.distance_feet = aft;

        res.delta_t_ms = snapped_ms - t_pa + cfg.console_offset_ms;
        res.delta_samples = ((res.delta_t_ms * 0.001) * fs).round() as i64;
        let (dm, dft) = dsp_core::delay_ms_to_distance(res.delta_t_ms, cfg.temp_celsius);
        res.delta_meters = dm;
        res.delta_feet = dft;

        res.alignment_status = if res.delta_t_ms.abs() <= 0.15 {
            dsp_core::AlignmentStatus::AlignedWithinTolerance
        } else if res.delta_t_ms > 0.0 {
            dsp_core::AlignmentStatus::DelayChannelPositive
        } else {
            dsp_core::AlignmentStatus::AcousticLeadsPaNegative
        };
        res.valid_lock = true;
        res.coaching_message = format!(
            "Manual Peak Override locked at {:.2} ms (Δt = {:+.2} ms).",
            snapped_ms, res.delta_t_ms
        );

        let updated = res.clone();
        drop(backline_guard);

        // Immediately sync any matching row in the Console Delay Cheat Sheet log
        let norm_ch = active_channel_num.unwrap_or("").trim().to_lowercase();
        let norm_lbl = active_label.unwrap_or("").trim().to_lowercase();
        if !norm_ch.is_empty() || !norm_lbl.is_empty() {
            let mut log = self.channel_log.lock().unwrap();
            if let Some(existing) = log.iter_mut().find(|item| {
                (!norm_ch.is_empty() && item.channel_number.trim().to_lowercase() == norm_ch)
                    || (!norm_lbl.is_empty() && item.label.trim().to_lowercase() == norm_lbl)
            }) {
                existing.t_acoustic_ms = updated.arrival_ms;
                existing.t_pa_ms = t_pa;
                existing.delta_t_ms = updated.delta_t_ms;
                existing.distance_meters = updated.delta_meters;
                existing.distance_feet = updated.delta_feet;
                existing.delta_samples = updated.delta_samples;
            }
        }

        Some(updated)
    }

    /// Recalculate all stored Channel Log entries when ambient temperature ($T$), sample rate ($f_s$),
    /// or the PA baseline ($t_{PA}$) is updated.
    pub fn recalculate_channel_log_with_config(&self, cfg: &AnalyzerConfig) {
        let t_pa = cfg.t_pa_baseline_ms.unwrap_or(24.15);
        let mut log = self.channel_log.lock().unwrap();
        for entry in log.iter_mut() {
            entry.t_pa_ms = t_pa;
            entry.sample_rate = cfg.sample_rate;
            entry.delta_t_ms = entry.t_acoustic_ms - t_pa + cfg.console_offset_ms;
            let (dm, dft) = dsp_core::delay_ms_to_distance(entry.delta_t_ms, cfg.temp_celsius);
            entry.distance_meters = dm;
            entry.distance_feet = dft;
            entry.delta_samples = ((entry.delta_t_ms * 0.001) * cfg.sample_rate).round() as i64;
        }
    }
}

/// Process a block of interleaved audio samples directly inside the real-time CoreAudio / ASIO callback:
/// 1. Taps the user-selected Measurement Mic channel and Console Solo Ref channel (e.g. Ch 1..32 on Dante)
///    BEFORE any ring-buffering or FFT processing, with zero allocations and zero mutex locks.
/// 2. Computes True Peak `max(|x[n]|)` per block and updates a 90 ms sliding-window RMS accumulator.
/// 3. Publishes True Peak, 90 ms RMS, and `-0.5 dBFS` latching CLIP state into lock-free atomics.
/// 4. Pushes `(meas, ref)` frames into the lock-free SPSC ring buffer for DSP cross-correlation.
#[inline]
fn process_realtime_audio_block<T: Copy, F: Fn(T) -> f32>(
    interleaved: &[T],
    channels: usize,
    to_f32: F,
    rms_alpha: f32,
    rms_state: &mut (f32, f32),
    atoms: &AtomicMeterBank,
    producer: &mut rtrb::Producer<(f32, f32)>,
) {
    // -0.5 dBFS linear threshold = 10^(-0.5 / 20) ≈ 0.9440609
    const CLIP_THRESHOLD_LINEAR: f32 = 0.944_060_9;

    let ch_count = channels.max(1);
    let meas_idx = (atoms.meas_channel_idx.load(Ordering::Relaxed) as usize).min(ch_count - 1);
    let ref_idx = (atoms.ref_channel_idx.load(Ordering::Relaxed) as usize).min(ch_count - 1);

    let mut block_peak1 = 0.0_f32;
    let mut block_peak2 = 0.0_f32;
    let (mut msq1, mut msq2) = *rms_state;
    let one_minus_alpha = 1.0 - rms_alpha;

    for frame in interleaved.chunks_exact(ch_count) {
        let raw1 = to_f32(frame[meas_idx]);
        let raw2 = to_f32(frame[ref_idx]);
        let in1 = if raw1.is_finite() { raw1 } else { 0.0 };
        let in2 = if raw2.is_finite() { raw2 } else { 0.0 };

        // 1. Direct Audio Thread Tap: True Peak & 90 ms Sliding Window RMS
        let abs1 = in1.abs();
        let abs2 = in2.abs();
        if abs1 > block_peak1 {
            block_peak1 = abs1;
        }
        if abs2 > block_peak2 {
            block_peak2 = abs2;
        }

        msq1 = one_minus_alpha * msq1 + rms_alpha * (in1 * in1);
        msq2 = one_minus_alpha * msq2 + rms_alpha * (in2 * in2);

        // 2. Push to lock-free DSP ring buffer
        let _ = producer.push((in1, in2));
    }

    *rms_state = (msq1, msq2);

    // 3. Publish lock-free atomic meter values (zero mutexes, zero allocations)
    atoms.callback_count.fetch_add(1, Ordering::Relaxed);
    atomic_max_f32(&atoms.in1_peak_max_linear, block_peak1);
    atomic_max_f32(&atoms.in2_peak_max_linear, block_peak2);
    atomic_store_f32(&atoms.in1_block_peak_linear, block_peak1);
    atomic_store_f32(&atoms.in2_block_peak_linear, block_peak2);

    let rms1_db = (10.0 * msq1.max(1e-12).log10()).clamp(-60.0, 0.0);
    let rms2_db = (10.0 * msq2.max(1e-12).log10()).clamp(-60.0, 0.0);
    atomic_store_f32(&atoms.in1_rms_dbfs, rms1_db);
    atomic_store_f32(&atoms.in2_rms_dbfs, rms2_db);

    if block_peak1 >= CLIP_THRESHOLD_LINEAR {
        atoms.in1_clip_latched.store(true, Ordering::Relaxed);
    }
    if block_peak2 >= CLIP_THRESHOLD_LINEAR {
        atoms.in2_clip_latched.store(true, Ordering::Relaxed);
    }
}

/// Spawn a background hardware audio listener thread when the user selects a physical CoreAudio/ASIO/WASAPI interface.
pub fn start_hardware_capture_if_selected(controller: Arc<EngineController>, device_id: &str) {
    let my_gen = controller
        .atomic_meters
        .stream_generation
        .fetch_add(1, Ordering::SeqCst)
        + 1;

    if device_id.starts_with("sim_") {
        let sr = if device_id == "sim_96k" { 96_000 } else { 48_000 };
        {
            let mut cfg = controller.config.lock().unwrap();
            cfg.sample_rate = sr as f32;
            cfg.fft_size = if sr == 96_000 { 32_768 } else { 16_384 };
            controller.recalculate_channel_log_with_config(&cfg);
        }
        *controller.audio_error.lock().unwrap() = None;
        controller.sync_channel_count_and_clamp(2);
        controller
            .atomic_meters
            .sample_rate
            .store(sr, Ordering::Relaxed);
        controller
            .atomic_meters
            .hardware_active
            .store(false, Ordering::Relaxed);
        controller
            .atomic_meters
            .callback_count
            .store(0, Ordering::Relaxed);
        atomic_store_f32(&controller.atomic_meters.in1_peak_max_linear, 0.0);
        atomic_store_f32(&controller.atomic_meters.in1_block_peak_linear, 0.0);
        atomic_store_f32(&controller.atomic_meters.in2_peak_max_linear, 0.0);
        atomic_store_f32(&controller.atomic_meters.in2_block_peak_linear, 0.0);
        atomic_store_f32(&controller.atomic_meters.in1_rms_dbfs, -60.0);
        atomic_store_f32(&controller.atomic_meters.in2_rms_dbfs, -60.0);
        return;
    }

    *controller.audio_error.lock().unwrap() = None;
    controller
        .atomic_meters
        .callback_count
        .store(0, Ordering::Relaxed);
    controller
        .atomic_meters
        .hardware_active
        .store(false, Ordering::Relaxed);

    // Immediately sync expected device channel count so UI dropdowns update without waiting for thread startup
    if let Some(dev_info) = list_input_devices().into_iter().find(|d| d.id == device_id) {
        controller.sync_channel_count_and_clamp(dev_info.max_input_channels);
    }

    let target_name = device_id.trim_start_matches("hw:").to_string();
    let ctrl_clone = Arc::clone(&controller);

    std::thread::spawn(move || {
        let host = cpal::default_host();
        let devices = match host.input_devices() {
            Ok(d) => d,
            Err(e) => {
                let msg = format!("Could not enumerate audio input devices: {}", e);
                eprintln!("{}", msg);
                *ctrl_clone.audio_error.lock().unwrap() = Some(msg);
                return;
            }
        };
        let Some(device) = devices.into_iter().find(|d| d.name().ok().as_deref() == Some(&target_name)) else {
            let msg = format!("Audio device '{}' not found.", target_name);
            eprintln!("{}", msg);
            *ctrl_clone.audio_error.lock().unwrap() = Some(msg);
            return;
        };

        // Build ordered list of candidate input stream configs:
        // 1. Default OS input config first
        // 2. Fallback supported configs sorted by highest channel count & F32 preference (for multi-channel CoreAudio/Dante)
        let mut candidates: Vec<cpal::SupportedStreamConfig> = Vec::new();
        if let Ok(def_cfg) = device.default_input_config() {
            candidates.push(def_cfg);
        }
        if let Ok(supported) = device.supported_input_configs() {
            let mut ranges: Vec<_> = supported.collect();
            ranges.sort_by(|a, b| {
                b.channels()
                    .cmp(&a.channels())
                    .then_with(|| {
                        let a_f32 = matches!(a.sample_format(), SampleFormat::F32);
                        let b_f32 = matches!(b.sample_format(), SampleFormat::F32);
                        b_f32.cmp(&a_f32)
                    })
            });
            for range in ranges {
                let target_sr = if range.min_sample_rate().0 <= 48_000
                    && range.max_sample_rate().0 >= 48_000
                {
                    cpal::SampleRate(48_000)
                } else {
                    range.max_sample_rate()
                };
                let cfg = range.with_sample_rate(target_sr);
                let already_present = candidates.iter().any(|c| {
                    c.channels() == cfg.channels()
                        && c.sample_rate() == cfg.sample_rate()
                        && c.sample_format() == cfg.sample_format()
                });
                if !already_present {
                    candidates.push(cfg);
                }
            }
        }

        if candidates.is_empty() {
            let msg = format!("Device '{}' reported no supported input configurations.", target_name);
            eprintln!("{}", msg);
            *ctrl_clone.audio_error.lock().unwrap() = Some(msg);
            return;
        }

        let mut active_stream: Option<(cpal::Stream, rtrb::Consumer<(f32, f32)>, u32, usize, usize)> = None;
        let mut last_err = String::new();

        for cand in candidates {
            let sample_rate = cand.sample_rate().0;
            let channels = cand.channels() as usize;
            let sample_format = cand.sample_format();
            let fft_size = if sample_rate >= 88_200 { 32_768 } else { 16_384 };

            let rms_window_sec = 0.090_f32;
            let rms_alpha = 1.0 - (-1.0 / ((sample_rate as f32) * rms_window_sec)).exp();
            let (mut producer, consumer) = rtrb::RingBuffer::<(f32, f32)>::new(fft_size * 4);
            let stream_config: StreamConfig = cand.into();
            let cb_ctrl = Arc::clone(&ctrl_clone);
            let err_ctrl = Arc::clone(&ctrl_clone);
            let mut rms_state = (1e-12_f32, 1e-12_f32);

            let err_fn = move |err| {
                let msg = format!("Audio stream error: {}", err);
                eprintln!("{}", msg);
                *err_ctrl.audio_error.lock().unwrap() = Some(msg);
            };

            let stream_res = match sample_format {
                SampleFormat::F32 => device.build_input_stream(
                    &stream_config,
                    move |data: &[f32], _: &cpal::InputCallbackInfo| {
                        process_realtime_audio_block(
                            data,
                            channels,
                            |s| s,
                            rms_alpha,
                            &mut rms_state,
                            &cb_ctrl.atomic_meters,
                            &mut producer,
                        );
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::I16 => device.build_input_stream(
                    &stream_config,
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        process_realtime_audio_block(
                            data,
                            channels,
                            |s| (s as f32) / 32768.0,
                            rms_alpha,
                            &mut rms_state,
                            &cb_ctrl.atomic_meters,
                            &mut producer,
                        );
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::I32 => device.build_input_stream(
                    &stream_config,
                    move |data: &[i32], _: &cpal::InputCallbackInfo| {
                        process_realtime_audio_block(
                            data,
                            channels,
                            |s| (s as f32) / 2_147_483_648.0,
                            rms_alpha,
                            &mut rms_state,
                            &cb_ctrl.atomic_meters,
                            &mut producer,
                        );
                    },
                    err_fn,
                    None,
                ),
                SampleFormat::U16 => device.build_input_stream(
                    &stream_config,
                    move |data: &[u16], _: &cpal::InputCallbackInfo| {
                        process_realtime_audio_block(
                            data,
                            channels,
                            |s| ((s as f32) - 32768.0) / 32768.0,
                            rms_alpha,
                            &mut rms_state,
                            &cb_ctrl.atomic_meters,
                            &mut producer,
                        );
                    },
                    err_fn,
                    None,
                ),
                other => {
                    last_err = format!("Unsupported sample format: {:?}", other);
                    continue;
                }
            };

            match stream_res {
                Ok(stream) => match stream.play() {
                    Ok(()) => {
                        active_stream = Some((stream, consumer, sample_rate, channels, fft_size));
                        break;
                    }
                    Err(e) => {
                        last_err = format!(
                            "stream.play() failed ({} ch @ {} Hz, {:?}): {}",
                            channels, sample_rate, sample_format, e
                        );
                        eprintln!("{}", last_err);
                    }
                },
                Err(e) => {
                    last_err = format!(
                        "build_input_stream() failed ({} ch @ {} Hz, {:?}): {}",
                        channels, sample_rate, sample_format, e
                    );
                    eprintln!("{}", last_err);
                }
            }
        }

        let Some((_stream, mut consumer, sample_rate, channels, fft_size)) = active_stream else {
            let msg = format!("Could not open '{}': {}", target_name, last_err);
            eprintln!("{}", msg);
            *ctrl_clone.audio_error.lock().unwrap() = Some(msg);
            return;
        };

        *ctrl_clone.audio_error.lock().unwrap() = None;
        ctrl_clone.sync_channel_count_and_clamp(channels as u16);
        {
            let mut cfg = ctrl_clone.config.lock().unwrap();
            cfg.sample_rate = sample_rate as f32;
            cfg.fft_size = fft_size;
            ctrl_clone.recalculate_channel_log_with_config(&cfg);
        }

        ctrl_clone
            .atomic_meters
            .sample_rate
            .store(sample_rate, Ordering::Relaxed);
        ctrl_clone
            .atomic_meters
            .hardware_active
            .store(true, Ordering::Relaxed);

        let mut onset_detector = TransientOnsetDetector::new(sample_rate as f32, -36.0, 12.0);
        let mut hist_in1 = vec![0.0_f32; fft_size];
        let mut hist_in2 = vec![0.0_f32; fft_size];
        let mut write_pos = 0_usize;
        let mut post_trigger_remaining: Option<usize> = None;
        let mut window_samples_remaining: Option<usize> = None;
        let mut active_window_hits: Vec<CorrelationAnalysisResult> = Vec::with_capacity(5);
        let two_sec_samples = (sample_rate as usize) * 2;

        loop {
            // Exit loop immediately if a newer stream generation was started
            if ctrl_clone
                .atomic_meters
                .stream_generation
                .load(Ordering::Relaxed)
                != my_gen
            {
                break;
            }

            while let Ok((in1, in2)) = consumer.pop() {
                hist_in1[write_pos] = in1;
                hist_in2[write_pos] = in2;
                write_pos = (write_pos + 1) % fft_size;

                if ctrl_clone.trigger_armed.load(Ordering::Relaxed)
                    && post_trigger_remaining.is_none()
                    && onset_detector.process_sample(in2)
                {
                    if window_samples_remaining.is_none() {
                        window_samples_remaining = Some(two_sec_samples);
                        active_window_hits.clear();
                    }
                    // Collect 75% of fft_size after onset so pre-roll is 25% of fft_size
                    post_trigger_remaining = Some((fft_size * 3) / 4);
                }

                if let Some(rem) = post_trigger_remaining {
                    if rem <= 1 {
                        post_trigger_remaining = None;
                        // Unwrap circular buffers in chronological order
                        let mut ordered_in1 = Vec::with_capacity(fft_size);
                        let mut ordered_in2 = Vec::with_capacity(fft_size);
                        ordered_in1.extend_from_slice(&hist_in1[write_pos..]);
                        ordered_in1.extend_from_slice(&hist_in1[..write_pos]);
                        ordered_in2.extend_from_slice(&hist_in2[write_pos..]);
                        ordered_in2.extend_from_slice(&hist_in2[..write_pos]);

                        *ctrl_clone.rolling_meas_in1.lock().unwrap() = ordered_in1.clone();
                        *ctrl_clone.rolling_ref_in2.lock().unwrap() = ordered_in2.clone();

                        let cfg = ctrl_clone.config.lock().unwrap().clone();
                        let mut analyzer = TimeAlignmentAnalyzer::new(cfg.fft_size);
                        let single_res =
                            analyzer.analyze_frame(&ordered_in1, &ordered_in2, &cfg, false);
                        if single_res.valid_lock && active_window_hits.len() < 5 {
                            active_window_hits.push(single_res);
                            *ctrl_clone.current_hit_history.lock().unwrap() =
                                active_window_hits.clone();
                        }

                        if active_window_hits.len() >= 5 {
                            let agg = TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(
                                &active_window_hits,
                                &cfg,
                                2.0,
                            );
                            *ctrl_clone.latest_backline_result.lock().unwrap() = Some(agg);
                            window_samples_remaining = None;
                            active_window_hits.clear();
                        }
                    } else {
                        post_trigger_remaining = Some(rem - 1);
                    }
                }

                if let Some(w_rem) = window_samples_remaining {
                    if w_rem <= 1 {
                        window_samples_remaining = None;
                        if !active_window_hits.is_empty() {
                            let cfg = ctrl_clone.config.lock().unwrap().clone();
                            let agg = TimeAlignmentAnalyzer::aggregate_multi_hit_cluster(
                                &active_window_hits,
                                &cfg,
                                2.0,
                            );
                            *ctrl_clone.latest_backline_result.lock().unwrap() = Some(agg);
                            active_window_hits.clear();
                        }
                    } else {
                        window_samples_remaining = Some(w_rem - 1);
                    }
                }
            }

            std::thread::sleep(std::time::Duration::from_millis(4));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lock_free_audio_callback_true_peak_rms_and_clip_latch() {
        let atoms = AtomicMeterBank::default();
        let (mut producer, _consumer) = rtrb::RingBuffer::<(f32, f32)>::new(4096);
        let fs = 48_000.0_f32;
        let rms_alpha = 1.0 - (-1.0 / (fs * 0.090)).exp();
        let mut rms_state = (1e-12_f32, 1e-12_f32);

        // Simulate 4800 frames (100 ms @ 48 kHz):
        // In 1: 0.50 peak (-6.02 dBFS)
        // In 2: 0.96 peak (-0.35 dBFS -> crosses -0.5 dBFS clip threshold!)
        let mut block = Vec::with_capacity(4800 * 2);
        for _ in 0..4800 {
            block.push(0.50_f32);
            block.push(0.96_f32);
        }

        process_realtime_audio_block(
            &block,
            2,
            |s| s,
            rms_alpha,
            &mut rms_state,
            &atoms,
            &mut producer,
        );

        let peak1 = atomic_load_f32(&atoms.in1_peak_max_linear);
        let peak2 = atomic_load_f32(&atoms.in2_peak_max_linear);
        let rms1_db = atomic_load_f32(&atoms.in1_rms_dbfs);
        let rms2_db = atomic_load_f32(&atoms.in2_rms_dbfs);

        assert!((peak1 - 0.50).abs() < 1e-5);
        assert!((peak2 - 0.96).abs() < 1e-5);
        assert!(rms1_db > -10.0 && rms1_db < -5.5);
        assert!(rms2_db > -4.0 && rms2_db <= 0.0);
        assert!(
            !atoms.in1_clip_latched.load(Ordering::Relaxed),
            "In 1 at -6.02 dBFS must not latch clip"
        );
        assert!(
            atoms.in2_clip_latched.load(Ordering::Relaxed),
            "In 2 at -0.35 dBFS (>= -0.5 dBFS) must latch clip"
        );
    }

    #[test]
    fn test_multichannel_32ch_dante_input_channel_routing() {
        let atoms = AtomicMeterBank::default();
        // Route Mic -> Ch 17 (0-based 16), Ref -> Ch 24 (0-based 23) on a 32-channel Dante stream
        atoms.active_max_input_channels.store(32, Ordering::Relaxed);
        atoms.meas_channel_idx.store(16, Ordering::Relaxed);
        atoms.ref_channel_idx.store(23, Ordering::Relaxed);

        let (mut producer, mut consumer) = rtrb::RingBuffer::<(f32, f32)>::new(1024);
        let fs = 48_000.0_f32;
        let rms_alpha = 1.0 - (-1.0 / (fs * 0.090)).exp();
        let mut rms_state = (1e-12_f32, 1e-12_f32);

        let frames = 256_usize;
        let channels = 32_usize;
        let mut block = vec![0.0_f32; frames * channels];
        for f in 0..frames {
            block[f * channels + 0] = 0.99; // Unused Ch 1 loud noise — must be ignored!
            block[f * channels + 16] = 0.25; // Ch 17 (Mic)
            block[f * channels + 23] = 0.75; // Ch 24 (Ref)
        }

        process_realtime_audio_block(
            &block,
            channels,
            |s| s,
            rms_alpha,
            &mut rms_state,
            &atoms,
            &mut producer,
        );

        let peak_mic = atomic_load_f32(&atoms.in1_peak_max_linear);
        let peak_ref = atomic_load_f32(&atoms.in2_peak_max_linear);
        assert!((peak_mic - 0.25).abs() < 1e-5);
        assert!((peak_ref - 0.75).abs() < 1e-5);
        assert!(!atoms.in1_clip_latched.load(Ordering::Relaxed));
        assert!(!atoms.in2_clip_latched.load(Ordering::Relaxed));

        let (pushed_mic, pushed_ref) = consumer.pop().expect("Expected sample pushed to DSP buffer");
        assert!((pushed_mic - 0.25).abs() < 1e-5);
        assert!((pushed_ref - 0.75).abs() < 1e-5);
    }
}

