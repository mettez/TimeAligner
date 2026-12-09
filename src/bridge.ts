import { invoke } from "@tauri-apps/api/core";
import {
  AlignmentStatus,
  AppStateSnapshot,
  CaptureMode,
  ChannelLogEntry,
  CorrelationAnalysisResult,
  FilterPreset,
  InputLevelMeters,
} from "./types";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export function speedOfSoundMps(tempC: number): number {
  return 331.3 + 0.606 * tempC;
}

export function delayMsToDistance(
  delayMs: number,
  tempC: number
): { meters: number; feet: number } {
  const c = speedOfSoundMps(tempC);
  const meters = delayMs * 0.001 * c;
  return { meters, feet: meters * 3.28084 };
}

function synthesizeEtcTrace(
  arrivalMs: number,
  paBleedMs: number | null,
  strongReflection: boolean,
  lowSnr: boolean
): { etc_db: number[]; etc_time_ms: number[] } {
  const points = 320;
  const maxMs = 85.0;
  const etc_db: number[] = [];
  const etc_time_ms: number[] = [];
  const noiseFloorDb = lowSnr ? -11.5 : -44.0;

  for (let i = 0; i <= points; i++) {
    const t = (i / points) * maxMs;
    etc_time_ms.push(t);

    // Base noise floor with slight organic ripple
    let mag = Math.pow(10, (noiseFloorDb + Math.sin(i * 1.7) * 2.2) / 20);

    // Isolated low-frequency pre-ripple (> 2.0 ms before P_max, rejected by Step C)
    if (arrivalMs >= 9.0) {
      const dtPre = t - (arrivalMs - 4.7);
      if (Math.abs(dtPre) <= 1.5) {
        const preEnv = Math.exp(-(dtPre * dtPre) / 0.22);
        mag += 0.26 * preEnv;
      }
    }

    // Direct Leading-Edge wavefront at arrivalMs + P_max speaker cone peak 0.55 ms later
    const dtDirect = t - arrivalMs;
    if (dtDirect >= -0.7) {
      const env =
        dtDirect < 0
          ? Math.exp(-(dtDirect * dtDirect) / 0.14)
          : Math.exp(-dtDirect / 1.15);
      mag += 0.86 * env;
    }

    const dtPmax = t - (arrivalMs + 0.55);
    if (dtPmax >= -0.5) {
      const env =
        dtPmax < 0
          ? Math.exp(-(dtPmax * dtPmax) / 0.12)
          : Math.exp(-dtPmax / 1.35);
      mag += 1.0 * env;
    }

    // Secondary Room/Floor Reflection (+7.5 ms after direct arrival)
    const dtRefl1 = t - (arrivalMs + 7.5);
    if (dtRefl1 >= -0.6) {
      const env =
        dtRefl1 < 0
          ? Math.exp(-(dtRefl1 * dtRefl1) / 0.2)
          : Math.exp(-dtRefl1 / 1.9);
      mag += (strongReflection ? 0.68 : 0.55) * env;
    }

    // Tertiary wall reflection (+13.8 ms after direct)
    const dtRefl2 = t - (arrivalMs + 13.8);
    if (dtRefl2 >= -0.6) {
      const env =
        dtRefl2 < 0
          ? Math.exp(-(dtRefl2 * dtRefl2) / 0.25)
          : Math.exp(-dtRefl2 / 2.6);
      mag += 0.34 * env;
    }

    const db = Math.max(-60, Math.min(0, 20 * Math.log10(mag)));
    etc_db.push(db);
  }

  return { etc_db, etc_time_ms };
}

function buildResult(
  sampleRate: number,
  tempC: number,
  arrivalMs: number,
  tPaMs: number,
  consoleOffsetMs: number,
  isStep1: boolean,
  polarityPositive: boolean,
  _paBleedMs: number | null,
  strongReflection: boolean,
  lowSnr: boolean
): CorrelationAnalysisResult {
  const { meters, feet } = delayMsToDistance(arrivalMs, tempC);
  const delta_t_ms = isStep1 ? 0 : arrivalMs - tPaMs + consoleOffsetMs;
  const delta_samples = Math.round(delta_t_ms * 0.001 * sampleRate);
  const deltaDist = delayMsToDistance(delta_t_ms, tempC);
  const snr_db = lowSnr ? 7.8 : strongReflection ? 17.6 : 22.4;
  const valid_lock = snr_db >= 10.0;
  const confidence_pct = Math.max(0, Math.min(99.5, ((snr_db - 6) / 18) * 100));

  let alignment_status: AlignmentStatus = "DelayChannelPositive";
  if (Math.abs(delta_t_ms) <= 0.15) {
    alignment_status = "AlignedWithinTolerance";
  } else if (delta_t_ms < 0) {
    alignment_status = "AcousticLeadsPaNegative";
  }

  let coaching_message = "";
  if (!valid_lock) {
    coaching_message = `Low SNR (${snr_db.toFixed(
      1
    )} dB) — Reflections or ambient noise dominant. Increase source level or solo channel.`;
  } else if (isStep1) {
    coaching_message = `PA Baseline locked with high confidence (SNR +${snr_db.toFixed(
      1
    )} dB). Direct wavefront isolated prior to room reflections.`;
  } else if (alignment_status === "DelayChannelPositive") {
    coaching_message = `PA arrives ${delta_t_ms.toFixed(
      2
    )} ms before stage backline. Apply +${delta_t_ms.toFixed(
      2
    )} ms input delay on console channel.`;
  } else if (alignment_status === "AcousticLeadsPaNegative") {
    coaching_message = `Acoustic backline arrives ${Math.abs(
      delta_t_ms
    ).toFixed(
      2
    )} ms BEFORE the PA (system DSP latency). Channel delay cannot advance time; use this source as zero-delay anchor or delay faster channels by +${Math.abs(
      delta_t_ms
    ).toFixed(2)} ms.`;
  } else {
    coaching_message = `Source is already time-aligned with PA within ${Math.abs(
      delta_t_ms
    ).toFixed(2)} ms (< 5 cm). No delay required.`;
  }

  const { etc_db, etc_time_ms } = synthesizeEtcTrace(
    arrivalMs,
    null,
    strongReflection,
    lowSnr
  );

  const rawHits = isStep1
    ? [arrivalMs]
    : [
        Number((arrivalMs - 0.03).toFixed(2)),
        Number(arrivalMs.toFixed(2)),
        Number((arrivalMs + 3.95).toFixed(2)), // Outlier (> +/- 1.5 ms) rejected by median filter
        Number((arrivalMs + 0.02).toFixed(2)),
      ];
  const acceptedHits = isStep1
    ? [arrivalMs]
    : [
        Number((arrivalMs - 0.03).toFixed(2)),
        Number(arrivalMs.toFixed(2)),
        Number((arrivalMs + 0.02).toFixed(2)),
      ];
  const rejectedOutliers = isStep1
    ? []
    : [Number((arrivalMs + 3.95).toFixed(2))];

  return {
    sample_rate: sampleRate,
    arrival_ms: arrivalMs,
    arrival_samples: (arrivalMs * 0.001) * sampleRate,
    distance_meters: meters,
    distance_feet: feet,
    delta_t_ms,
    delta_samples,
    delta_meters: deltaDist.meters,
    delta_feet: deltaDist.feet,
    polarity_positive: polarityPositive,
    snr_db,
    dynamic_range_db: snr_db + 1.8,
    global_max_ms: Number((arrivalMs + 0.55).toFixed(2)),
    rejected_reflections: [
      ...(arrivalMs >= 9.0
        ? [
            {
              time_ms: Number((arrivalMs - 4.7).toFixed(2)),
              level_db: -11.5,
              is_global_max: false,
            },
          ]
        : []),
      {
        time_ms: Number((arrivalMs + 7.5).toFixed(2)),
        level_db: -5.2,
        is_global_max: false,
      },
      {
        time_ms: Number((arrivalMs + 13.8).toFixed(2)),
        level_db: -9.4,
        is_global_max: false,
      },
    ],
    raw_hit_arrivals_ms: rawHits,
    accepted_hit_arrivals_ms: acceptedHits,
    rejected_outlier_arrivals_ms: rejectedOutliers,
    cluster_spread_ms: isStep1 ? 0.0 : 0.05,
    capture_window_sec: 2.0,
    confidence_pct,
    valid_lock,
    alignment_status,
    pa_bleed_detected_at_ms: null,
    coaching_message,
    etc_db,
    etc_time_ms,
  };
}

// Fallback in-browser state when running in Vite preview outside Tauri binary
let browserState: AppStateSnapshot = (() => {
  const sr = 48000;
  const temp = 21.0;
  const tPa = 24.15;
  const paRes = buildResult(sr, temp, tPa, tPa, 0, true, true, null, false, false);
  const snareRes = buildResult(
    sr,
    temp,
    38.97,
    tPa,
    0,
    false,
    true,
    null,
    false,
    false
  );

  const initialPresets: Array<{
    ch: string;
    label: string;
    preset: FilterPreset;
    ms: number;
    pol: boolean;
  }> = [
    { ch: "Ch 01", label: "Kick", preset: "KickBassAmp", ms: 38.4, pol: true },
    { ch: "Ch 02", label: "Snare", preset: "SnarePercussion", ms: 38.97, pol: true },
    { ch: "Ch 05", label: "Toms", preset: "SnarePercussion", ms: 38.8, pol: true },
    { ch: "Ch 09", label: "Bass Cab", preset: "KickBassAmp", ms: 40.12, pol: false },
    { ch: "Ch 11", label: "Gtr Cab", preset: "GuitarCabKeys", ms: 19.95, pol: true },
    { ch: "Ch 14", label: "Brass", preset: "BrassHornsVox", ms: 34.1, pol: true },
  ];

  const log: ChannelLogEntry[] = initialPresets.map((item, idx) => {
    const r = buildResult(sr, temp, item.ms, tPa, 0, false, item.pol, null, false, false);
    return {
      id: `log_${idx + 1}`,
      channel_number: item.ch,
      label: item.label,
      filter_preset: item.preset,
      capture_mode: "MutedPaPureAcoustic",
      t_acoustic_ms: r.arrival_ms,
      t_pa_ms: tPa,
      delta_t_ms: r.delta_t_ms,
      distance_meters: r.delta_meters,
      distance_feet: r.delta_feet,
      delta_samples: r.delta_samples,
      sample_rate: sr,
      polarity_positive: item.pol,
      snr_db: r.snr_db,
      confidence_pct: r.confidence_pct,
      timestamp: "Soundcheck Baseline",
      etc_db: r.etc_db,
      etc_time_ms: r.etc_time_ms,
    };
  });

  return {
    config: {
      sample_rate: sr,
      fft_size: 16384,
      temp_celsius: temp,
      filter_preset: "SnarePercussion",
      custom_hp_hz: 150,
      custom_lp_hz: 6000,
      capture_mode: "MutedPaPureAcoustic",
      t_pa_baseline_ms: null,
      console_offset_ms: 0,
      min_snr_db: 10,
      envelope_smooth_ms: 0.35,
      early_arrival_lookback_ms: 1.5,
      early_arrival_threshold_db: 6.0,
      etc_window_ms: 85,
    },
    speed_of_sound_mps: speedOfSoundMps(temp),
    meters: {
      in1_meas_dbfs: -60.0,
      in2_ref_dbfs: -60.0,
      in1_rms_dbfs: -60.0,
      in2_rms_dbfs: -60.0,
      in1_clipping: false,
      in2_clipping: false,
      sample_rate: sr,
      hardware_active: false,
      trigger_armed: true,
      callback_count: 0,
    },
    active_device_id: "sim_48k",
    meas_input_channel: 1,
    ref_input_channel: 2,
    active_input_channel_count: 2,
    audio_error: null,
    available_devices: [
      {
        id: "sim_48k",
        name: "Virtual FOH Stage & PA Simulator (48.0 kHz)",
        max_input_channels: 2,
        default_sample_rate: 48000,
        is_default: true,
      },
      {
        id: "sim_96k",
        name: "Virtual FOH Stage & PA Simulator (96.0 kHz)",
        max_input_channels: 2,
        default_sample_rate: 96000,
        is_default: false,
      },
    ],
    latest_pa_result: null,
    latest_backline_result: snareRes,
    channel_log: log,
  };
})();

export async function fetchAppSnapshot(): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("get_app_snapshot");
  }
  return structuredClone(browserState);
}

export async function fetchLiveInputMeters(): Promise<InputLevelMeters> {
  if (isTauriRuntime()) {
    return invoke<InputLevelMeters>("get_live_input_meters");
  }
  const snap = structuredClone(browserState.meters);
  // Decay transient peak back to silent floor after read in browser preview fallback
  browserState.meters.in1_meas_dbfs = -60.0;
  browserState.meters.in2_ref_dbfs = -60.0;
  browserState.meters.in1_rms_dbfs = -60.0;
  browserState.meters.in2_rms_dbfs = -60.0;
  return snap;
}

export async function clearInputClipLatch(
  channel: number
): Promise<InputLevelMeters> {
  if (isTauriRuntime()) {
    return invoke<InputLevelMeters>("clear_input_clip_latch", { channel });
  }
  if (channel === 1 || channel === 0) {
    browserState.meters.in1_clipping = false;
  }
  if (channel === 2 || channel === 0) {
    browserState.meters.in2_clipping = false;
  }
  return structuredClone(browserState.meters);
}

export function injectBrowserTransientPeak(
  peak1Db: number,
  peak2Db: number
): void {
  browserState.meters.in1_meas_dbfs = Math.max(
    browserState.meters.in1_meas_dbfs,
    peak1Db
  );
  browserState.meters.in2_ref_dbfs = Math.max(
    browserState.meters.in2_ref_dbfs,
    peak2Db
  );
  browserState.meters.in1_rms_dbfs = Math.max(-60.0, peak1Db - 4.5);
  browserState.meters.in2_rms_dbfs = Math.max(-60.0, peak2Db - 4.5);
  if (peak1Db >= -0.5) browserState.meters.in1_clipping = true;
  if (peak2Db >= -0.5) browserState.meters.in2_clipping = true;
}

export async function selectAudioDevice(
  deviceId: string
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("set_audio_device", { deviceId });
  }
  browserState.active_device_id = deviceId;
  const dev = browserState.available_devices.find((d) => d.id === deviceId);
  const maxCh = Math.max(1, dev?.max_input_channels ?? 2);
  browserState.active_input_channel_count = maxCh;
  if (browserState.meas_input_channel > maxCh) {
    browserState.meas_input_channel = 1;
  }
  if (browserState.ref_input_channel > maxCh) {
    browserState.ref_input_channel = maxCh >= 2 ? 2 : 1;
  }
  const sr = deviceId === "sim_96k" ? 96000 : 48000;
  browserState.config.sample_rate = sr;
  browserState.meters.sample_rate = sr;
  return updateEnvironmentAndConfig(
    browserState.config.temp_celsius,
    browserState.config.filter_preset,
    browserState.config.capture_mode,
    browserState.config.console_offset_ms,
    browserState.config.t_pa_baseline_ms
  );
}

export async function selectInputChannels(
  measChannel: number,
  refChannel: number
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("set_input_channels", {
      measChannel,
      refChannel,
    });
  }
  const maxCh = Math.max(1, browserState.active_input_channel_count);
  browserState.meas_input_channel = Math.max(1, Math.min(maxCh, measChannel));
  browserState.ref_input_channel = Math.max(1, Math.min(maxCh, refChannel));
  return structuredClone(browserState);
}

export async function updateEnvironmentAndConfig(
  tempCelsius: number,
  filterPreset: FilterPreset,
  captureMode: CaptureMode,
  consoleOffsetMs: number,
  tPaManualOverrideMs: number | null
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("update_environment_and_config", {
      tempCelsius,
      filterPreset,
      captureMode,
      consoleOffsetMs,
      tPaManualOverrideMs,
    });
  }

  browserState.config.temp_celsius = tempCelsius;
  browserState.config.filter_preset = filterPreset;
  browserState.config.capture_mode = captureMode;
  browserState.config.console_offset_ms = consoleOffsetMs;
  if (tPaManualOverrideMs !== null) {
    browserState.config.t_pa_baseline_ms = tPaManualOverrideMs;
  }
  browserState.speed_of_sound_mps = speedOfSoundMps(tempCelsius);

  const tPa = browserState.config.t_pa_baseline_ms ?? 24.15;
  const sr = browserState.config.sample_rate;

  if (browserState.latest_backline_result) {
    const b = browserState.latest_backline_result;
    b.sample_rate = sr;
    b.delta_t_ms = b.arrival_ms - tPa + consoleOffsetMs;
    b.delta_samples = Math.round(b.delta_t_ms * 0.001 * sr);
    const dDist = delayMsToDistance(b.delta_t_ms, tempCelsius);
    b.delta_meters = dDist.meters;
    b.delta_feet = dDist.feet;
    const aDist = delayMsToDistance(b.arrival_ms, tempCelsius);
    b.distance_meters = aDist.meters;
    b.distance_feet = aDist.feet;
  }

  browserState.channel_log = browserState.channel_log.map((entry) => {
    const delta_t_ms = entry.t_acoustic_ms - tPa + consoleOffsetMs;
    const dDist = delayMsToDistance(delta_t_ms, tempCelsius);
    return {
      ...entry,
      t_pa_ms: tPa,
      sample_rate: sr,
      delta_t_ms,
      distance_meters: dDist.meters,
      distance_feet: dDist.feet,
      delta_samples: Math.round(delta_t_ms * 0.001 * sr),
    };
  });

  return structuredClone(browserState);
}

export async function triggerPaCalibration(
  simPaDelayMs?: number,
  simInvertPolarity?: boolean
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("run_pa_calibration", {
      simPaDelayMs: simPaDelayMs ?? null,
      simInvertPolarity: simInvertPolarity ?? false,
    });
  }

  const targetMs = simPaDelayMs ?? browserState.config.t_pa_baseline_ms ?? 24.15;
  const res = buildResult(
    browserState.config.sample_rate,
    browserState.config.temp_celsius,
    targetMs,
    targetMs,
    browserState.config.console_offset_ms,
    true,
    !(simInvertPolarity ?? false),
    null,
    false,
    false
  );
  browserState.latest_pa_result = res;
  browserState.config.t_pa_baseline_ms = res.arrival_ms;
  return updateEnvironmentAndConfig(
    browserState.config.temp_celsius,
    browserState.config.filter_preset,
    browserState.config.capture_mode,
    browserState.config.console_offset_ms,
    res.arrival_ms
  );
}

export async function triggerBacklineCapture(
  simAcousticDelayMs?: number,
  simScenario?: string
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("run_backline_capture", {
      simAcousticDelayMs: simAcousticDelayMs ?? null,
      simScenario: simScenario ?? null,
    });
  }

  const tPa = browserState.config.t_pa_baseline_ms ?? 24.15;
  const scenario = simScenario ?? "standard";
  let arrivalMs = simAcousticDelayMs ?? 38.97;
  let polPos = true;
  let strongRefl = false;
  let lowSnr = false;

  if (scenario === "reflection_stronger") {
    strongRefl = true;
  } else if (scenario === "negative_delta_acoustic_leads") {
    arrivalMs = Math.max(8.0, tPa - 5.75);
  } else if (scenario === "inverted_polarity") {
    polPos = false;
  } else if (scenario === "low_snr_noisy") {
    lowSnr = true;
  }

  browserState.latest_backline_result = buildResult(
    browserState.config.sample_rate,
    browserState.config.temp_celsius,
    arrivalMs,
    tPa,
    browserState.config.console_offset_ms,
    false,
    polPos,
    null,
    strongRefl,
    lowSnr
  );

  return structuredClone(browserState);
}

export async function saveReadingToLog(
  channelNumber: string,
  label: string,
  timestamp: string
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("save_reading_to_channel_log", {
      channelNumber,
      label,
      timestamp,
    });
  }

  const latest = browserState.latest_backline_result;
  if (latest) {
    const normCh = channelNumber.trim().toLowerCase();
    const normLbl = label.trim().toLowerCase();
    const existingIdx = browserState.channel_log.findIndex(
      (item) =>
        item.channel_number.trim().toLowerCase() === normCh ||
        (normLbl.length > 0 && item.label.trim().toLowerCase() === normLbl)
    );

    const newEntry: ChannelLogEntry = {
      id:
        existingIdx >= 0
          ? browserState.channel_log[existingIdx].id
          : `log_${Date.now()}`,
      channel_number: channelNumber,
      label,
      filter_preset: browserState.config.filter_preset,
      capture_mode: browserState.config.capture_mode,
      t_acoustic_ms: latest.arrival_ms,
      t_pa_ms: browserState.config.t_pa_baseline_ms ?? 24.15,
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
    };

    if (existingIdx >= 0) {
      browserState.channel_log[existingIdx] = newEntry;
    } else {
      browserState.channel_log.push(newEntry);
    }
  }
  return structuredClone(browserState);
}

export async function removeChannelLogEntry(
  entryId: string
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("delete_channel_log_entry", { entryId });
  }
  browserState.channel_log = browserState.channel_log.filter(
    (item) => item.id !== entryId
  );
  return structuredClone(browserState);
}

export async function clearAllChannelLog(): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("clear_all_channel_log");
  }
  browserState.channel_log = [];
  return structuredClone(browserState);
}

export async function resetPaCalibration(): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("reset_pa_calibration");
  }
  browserState.config.t_pa_baseline_ms = null;
  browserState.latest_pa_result = null;
  return structuredClone(browserState);
}

export async function overrideAcousticPeak(
  clickedTimeMs: number,
  channelNumber?: string,
  label?: string
): Promise<AppStateSnapshot> {
  if (isTauriRuntime()) {
    return invoke<AppStateSnapshot>("override_acoustic_peak", {
      clickedTimeMs,
      channelNumber: channelNumber ?? null,
      label: label ?? null,
    });
  }

  const latest = browserState.latest_backline_result;
  if (latest) {
    // Snap clickedTimeMs to nearest local peak within +/- 3.5 ms
    let bestTime = clickedTimeMs;
    let bestDb = -120.0;
    const len = Math.min(latest.etc_time_ms.length, latest.etc_db.length);
    for (let i = 0; i < len; i++) {
      const t = latest.etc_time_ms[i];
      if (Math.abs(t - clickedTimeMs) <= 3.5) {
        const db = latest.etc_db[i];
        const isLocalMax =
          (i === 0 || db >= latest.etc_db[i - 1]) &&
          (i + 1 === len || db >= latest.etc_db[i + 1]);
        if (isLocalMax && db > bestDb) {
          bestDb = db;
          bestTime = t;
        }
      }
    }
    if (bestDb <= -119.0) {
      for (let i = 0; i < len; i++) {
        const t = latest.etc_time_ms[i];
        if (Math.abs(t - clickedTimeMs) <= 3.5 && latest.etc_db[i] > bestDb) {
          bestDb = latest.etc_db[i];
          bestTime = t;
        }
      }
    }

    const sr = browserState.config.sample_rate;
    const temp = browserState.config.temp_celsius;
    const tPa = browserState.config.t_pa_baseline_ms ?? 24.15;
    const offset = browserState.config.console_offset_ms;

    latest.arrival_ms = Number(bestTime.toFixed(2));
    latest.arrival_samples = latest.arrival_ms * 0.001 * sr;
    const aDist = delayMsToDistance(latest.arrival_ms, temp);
    latest.distance_meters = aDist.meters;
    latest.distance_feet = aDist.feet;

    latest.delta_t_ms = latest.arrival_ms - tPa + offset;
    latest.delta_samples = Math.round(latest.delta_t_ms * 0.001 * sr);
    const dDist = delayMsToDistance(latest.delta_t_ms, temp);
    latest.delta_meters = dDist.meters;
    latest.delta_feet = dDist.feet;
    latest.valid_lock = true;
    latest.alignment_status =
      Math.abs(latest.delta_t_ms) <= 0.15
        ? "AlignedWithinTolerance"
        : latest.delta_t_ms < 0
        ? "AcousticLeadsPaNegative"
        : "DelayChannelPositive";

    const normCh = (channelNumber ?? "").trim().toLowerCase();
    const normLbl = (label ?? "").trim().toLowerCase();
    if (normCh.length > 0 || normLbl.length > 0) {
      const idx = browserState.channel_log.findIndex(
        (item) =>
          (normCh.length > 0 &&
            item.channel_number.trim().toLowerCase() === normCh) ||
          (normLbl.length > 0 && item.label.trim().toLowerCase() === normLbl)
      );
      if (idx >= 0) {
        browserState.channel_log[idx] = {
          ...browserState.channel_log[idx],
          t_acoustic_ms: latest.arrival_ms,
          t_pa_ms: tPa,
          delta_t_ms: latest.delta_t_ms,
          distance_meters: latest.delta_meters,
          distance_feet: latest.delta_feet,
          delta_samples: latest.delta_samples,
        };
      }
    }
  }
  return structuredClone(browserState);
}

