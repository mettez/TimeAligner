export type FilterPreset =
  | "BroadbandPaCal"
  | "SnarePercussion"
  | "KickBassAmp"
  | "GuitarCabKeys"
  | "BrassHornsVox"
  | "Custom";

export type CaptureMode = "MutedPaPureAcoustic" | "LivePaDualPeak";

export type AlignmentStatus =
  | "DelayChannelPositive"
  | "AcousticLeadsPaNegative"
  | "AlignedWithinTolerance";

export interface AnalyzerConfig {
  sample_rate: number;
  fft_size: number;
  temp_celsius: number;
  filter_preset: FilterPreset;
  custom_hp_hz: number;
  custom_lp_hz: number;
  capture_mode: CaptureMode;
  t_pa_baseline_ms: number | null;
  console_offset_ms: number;
  min_snr_db: number;
  envelope_smooth_ms: number;
  early_arrival_lookback_ms: number;
  early_arrival_threshold_db: number;
  etc_window_ms: number;
}

export interface RejectedReflectionPeak {
  time_ms: number;
  level_db: number;
  is_global_max: boolean;
}

export interface InputLevelMeters {
  in1_meas_dbfs: number;
  in2_ref_dbfs: number;
  in1_rms_dbfs: number;
  in2_rms_dbfs: number;
  in1_clipping: boolean;
  in2_clipping: boolean;
  sample_rate: number;
  hardware_active: boolean;
  trigger_armed: boolean;
  callback_count?: number;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  max_input_channels: number;
  default_sample_rate: number;
  is_default: boolean;
}

export interface CorrelationAnalysisResult {
  sample_rate: number;
  arrival_ms: number;
  arrival_samples: number;
  distance_meters: number;
  distance_feet: number;
  delta_t_ms: number;
  delta_samples: number;
  delta_meters: number;
  delta_feet: number;
  polarity_positive: boolean;
  snr_db: number;
  dynamic_range_db: number;
  global_max_ms: number;
  rejected_reflections: RejectedReflectionPeak[];
  raw_hit_arrivals_ms: number[];
  accepted_hit_arrivals_ms: number[];
  rejected_outlier_arrivals_ms: number[];
  cluster_spread_ms: number;
  capture_window_sec: number;
  confidence_pct: number;
  valid_lock: boolean;
  alignment_status: AlignmentStatus;
  pa_bleed_detected_at_ms: number | null;
  coaching_message: string;
  etc_db: number[];
  etc_time_ms: number[];
}

export interface ChannelLogEntry {
  id: string;
  channel_number: string;
  label: string;
  filter_preset: FilterPreset;
  capture_mode: CaptureMode;
  t_acoustic_ms: number;
  t_pa_ms: number;
  delta_t_ms: number;
  distance_meters: number;
  distance_feet: number;
  delta_samples: number;
  sample_rate: number;
  polarity_positive: boolean;
  snr_db: number;
  confidence_pct: number;
  timestamp: string;
  etc_db: number[];
  etc_time_ms: number[];
}

export interface AppStateSnapshot {
  config: AnalyzerConfig;
  speed_of_sound_mps: number;
  meters: InputLevelMeters;
  active_device_id: string;
  available_devices: AudioDeviceInfo[];
  meas_input_channel: number;
  ref_input_channel: number;
  active_input_channel_count: number;
  audio_error?: string | null;
  latest_pa_result: CorrelationAnalysisResult | null;
  latest_backline_result: CorrelationAnalysisResult | null;
  channel_log: ChannelLogEntry[];
}

