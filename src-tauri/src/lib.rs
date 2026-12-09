//! Tauri v2 Backend Commands & State Bridge for TimeAligner FOH Utility

use audio_engine::{
    list_input_devices, start_hardware_capture_if_selected, AudioDeviceInfo, ChannelLogEntry,
    EngineController, InputLevelMeters,
};
use dsp_core::{
    delay_ms_to_distance, speed_of_sound_mps, AnalyzerConfig, CaptureMode,
    CorrelationAnalysisResult, FilterPreset,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tauri::State;

/// Unified application snapshot returned to the FOH UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppStateSnapshot {
    pub config: AnalyzerConfig,
    pub speed_of_sound_mps: f32,
    pub meters: InputLevelMeters,
    pub active_device_id: String,
    pub available_devices: Vec<AudioDeviceInfo>,
    /// Selected 1-based hardware input channel for Measurement Mic (FOH Mic)
    pub meas_input_channel: u16,
    /// Selected 1-based hardware input channel for Console Solo Ref
    pub ref_input_channel: u16,
    /// Total available input channels on the active audio device (e.g. 32 for Dante Virtual Soundcard)
    pub active_input_channel_count: u16,
    /// Diagnostic error message if opening or playing the hardware audio stream failed
    pub audio_error: Option<String>,
    pub latest_pa_result: Option<CorrelationAnalysisResult>,
    pub latest_backline_result: Option<CorrelationAnalysisResult>,
    pub channel_log: Vec<ChannelLogEntry>,
}

#[tauri::command]
fn get_app_snapshot(state: State<'_, Arc<EngineController>>) -> AppStateSnapshot {
    let cfg = state.config.lock().unwrap().clone();
    let meters = state.read_live_meters(false);
    let active_device_id = state.active_device_id.lock().unwrap().clone();
    let (meas_input_channel, ref_input_channel, active_input_channel_count) =
        state.get_input_channel_routing();
    let audio_error = state.audio_error.lock().unwrap().clone();
    let latest_pa_result = state.latest_pa_result.lock().unwrap().clone();
    let latest_backline_result = state.latest_backline_result.lock().unwrap().clone();
    let channel_log = state.channel_log.lock().unwrap().clone();

    AppStateSnapshot {
        speed_of_sound_mps: speed_of_sound_mps(cfg.temp_celsius),
        config: cfg,
        meters,
        active_device_id,
        available_devices: list_input_devices(),
        meas_input_channel,
        ref_input_channel,
        active_input_channel_count,
        audio_error,
        latest_pa_result,
        latest_backline_result,
        channel_log,
    }
}

/// Lock-free 60 FPS meter tap command read directly from atomic registers populated inside
/// the CoreAudio / ASIO callback thread (zero mutex locks, zero heap allocations).
#[tauri::command]
fn get_live_input_meters(state: State<'_, Arc<EngineController>>) -> InputLevelMeters {
    state.read_live_meters(true)
}

#[tauri::command]
fn clear_input_clip_latch(
    state: State<'_, Arc<EngineController>>,
    channel: u8,
) -> InputLevelMeters {
    state.clear_clip_latch(channel);
    state.read_live_meters(false)
}

#[tauri::command]
fn set_audio_device(
    state: State<'_, Arc<EngineController>>,
    device_id: String,
) -> AppStateSnapshot {
    *state.active_device_id.lock().unwrap() = device_id.clone();
    start_hardware_capture_if_selected(Arc::clone(&state), &device_id);
    get_app_snapshot(state)
}

#[tauri::command]
fn set_input_channels(
    state: State<'_, Arc<EngineController>>,
    meas_channel: u16,
    ref_channel: u16,
) -> AppStateSnapshot {
    state.set_input_channel_routing(meas_channel, ref_channel);
    get_app_snapshot(state)
}

#[tauri::command]
fn update_environment_and_config(
    state: State<'_, Arc<EngineController>>,
    temp_celsius: f32,
    filter_preset: FilterPreset,
    capture_mode: CaptureMode,
    console_offset_ms: f32,
    t_pa_manual_override_ms: Option<f32>,
) -> AppStateSnapshot {
    {
        let mut cfg = state.config.lock().unwrap();
        cfg.temp_celsius = temp_celsius.clamp(-20.0, 55.0);
        cfg.filter_preset = filter_preset;
        cfg.capture_mode = capture_mode;
        cfg.console_offset_ms = console_offset_ms.clamp(-50.0, 50.0);
        if let Some(pa_ms) = t_pa_manual_override_ms {
            cfg.t_pa_baseline_ms = Some(pa_ms.clamp(0.1, 250.0));
        }
        state.recalculate_channel_log_with_config(&cfg);
    }

    // Also update the current backline result delta_t and distances immediately
    let cfg = state.config.lock().unwrap().clone();
    if let Some(ref mut backline) = *state.latest_backline_result.lock().unwrap() {
        let t_pa = cfg.t_pa_baseline_ms.unwrap_or(24.15);
        backline.delta_t_ms = backline.arrival_ms - t_pa + cfg.console_offset_ms;
        backline.delta_samples = ((backline.delta_t_ms * 0.001) * cfg.sample_rate).round() as i64;
        let (dm, dft) = delay_ms_to_distance(backline.delta_t_ms, cfg.temp_celsius);
        backline.delta_meters = dm;
        backline.delta_feet = dft;
        let (am, aft) = delay_ms_to_distance(backline.arrival_ms, cfg.temp_celsius);
        backline.distance_meters = am;
        backline.distance_feet = aft;
    }

    get_app_snapshot(state)
}

#[tauri::command]
fn run_pa_calibration(
    state: State<'_, Arc<EngineController>>,
    sim_pa_delay_ms: Option<f32>,
    sim_invert_polarity: Option<bool>,
) -> AppStateSnapshot {
    let _ = state.trigger_pa_calibration(sim_pa_delay_ms, sim_invert_polarity.unwrap_or(false));
    get_app_snapshot(state)
}

#[tauri::command]
fn run_backline_capture(
    state: State<'_, Arc<EngineController>>,
    sim_acoustic_delay_ms: Option<f32>,
    sim_scenario: Option<String>,
) -> AppStateSnapshot {
    let _ = state.trigger_backline_capture(sim_acoustic_delay_ms, sim_scenario);
    get_app_snapshot(state)
}

#[tauri::command]
fn save_reading_to_channel_log(
    state: State<'_, Arc<EngineController>>,
    channel_number: String,
    label: String,
    timestamp: String,
) -> AppStateSnapshot {
    let cfg = state.config.lock().unwrap().clone();
    let Some(latest) = state.latest_backline_result.lock().unwrap().clone() else {
        return get_app_snapshot(state);
    };

    let mut log = state.channel_log.lock().unwrap();
    let norm_ch = channel_number.trim().to_lowercase();
    let norm_lbl = label.trim().to_lowercase();

    if let Some(existing) = log.iter_mut().find(|item| {
        item.channel_number.trim().to_lowercase() == norm_ch
            || (!norm_lbl.is_empty() && item.label.trim().to_lowercase() == norm_lbl)
    }) {
        existing.channel_number = channel_number;
        existing.label = label;
        existing.filter_preset = cfg.filter_preset;
        existing.capture_mode = cfg.capture_mode;
        existing.t_acoustic_ms = latest.arrival_ms;
        existing.t_pa_ms = cfg.t_pa_baseline_ms.unwrap_or(24.15);
        existing.delta_t_ms = latest.delta_t_ms;
        existing.distance_meters = latest.delta_meters;
        existing.distance_feet = latest.delta_feet;
        existing.delta_samples = latest.delta_samples;
        existing.sample_rate = latest.sample_rate;
        existing.polarity_positive = latest.polarity_positive;
        existing.snr_db = latest.snr_db;
        existing.confidence_pct = latest.confidence_pct;
        existing.timestamp = timestamp;
        existing.etc_db = latest.etc_db;
        existing.etc_time_ms = latest.etc_time_ms;
    } else {
        let entry_id = format!("log_{}", log.len() + 1);
        log.push(ChannelLogEntry {
            id: entry_id,
            channel_number,
            label,
            filter_preset: cfg.filter_preset,
            capture_mode: cfg.capture_mode,
            t_acoustic_ms: latest.arrival_ms,
            t_pa_ms: cfg.t_pa_baseline_ms.unwrap_or(24.15),
            delta_t_ms: latest.delta_t_ms,
            distance_meters: latest.delta_meters,
            distance_feet: latest.delta_feet,
            delta_samples: latest.delta_samples,
            sample_rate: latest.sample_rate,
            polarity_positive: latest.polarity_positive,
            snr_db: latest.snr_db,
            confidence_pct: latest.confidence_pct,
            timestamp,
            etc_db: latest.etc_db,
            etc_time_ms: latest.etc_time_ms,
        });
    }
    drop(log);

    get_app_snapshot(state)
}

#[tauri::command]
fn delete_channel_log_entry(
    state: State<'_, Arc<EngineController>>,
    entry_id: String,
) -> AppStateSnapshot {
    let mut log = state.channel_log.lock().unwrap();
    log.retain(|item| item.id != entry_id);
    drop(log);
    get_app_snapshot(state)
}

#[tauri::command]
fn clear_all_channel_log(state: State<'_, Arc<EngineController>>) -> AppStateSnapshot {
    state.channel_log.lock().unwrap().clear();
    get_app_snapshot(state)
}

#[tauri::command]
fn reset_pa_calibration(state: State<'_, Arc<EngineController>>) -> AppStateSnapshot {
    state.config.lock().unwrap().t_pa_baseline_ms = None;
    *state.latest_pa_result.lock().unwrap() = None;
    get_app_snapshot(state)
}

#[tauri::command]
fn override_acoustic_peak(
    state: State<'_, Arc<EngineController>>,
    clicked_time_ms: f32,
    channel_number: Option<String>,
    label: Option<String>,
) -> AppStateSnapshot {
    let _ = state.override_acoustic_peak_at_ms(
        clicked_time_ms,
        channel_number.as_deref(),
        label.as_deref(),
    );
    get_app_snapshot(state)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let controller = EngineController::new();
    tauri::Builder::default()
        .manage(controller)
        .invoke_handler(tauri::generate_handler![
            get_app_snapshot,
            get_live_input_meters,
            clear_input_clip_latch,
            set_audio_device,
            set_input_channels,
            update_environment_and_config,
            run_pa_calibration,
            run_backline_capture,
            save_reading_to_channel_log,
            delete_channel_log_entry,
            clear_all_channel_log,
            reset_pa_calibration,
            override_acoustic_peak,
        ])
        .run(tauri::generate_context!())
        .expect("error while running TimeAligner Tauri application");
}

