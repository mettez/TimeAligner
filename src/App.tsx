import React, { useEffect, useRef, useState } from "react";
import {
  clearAllChannelLog,
  clearInputClipLatch,
  fetchAppSnapshot,
  fetchLiveInputMeters,
  injectBrowserTransientPeak,
  overrideAcousticPeak,
  removeChannelLogEntry,
  resetPaCalibration,
  saveReadingToLog,
  selectAudioDevice,
  selectInputChannels,
  triggerBacklineCapture,
  triggerPaCalibration,
  updateEnvironmentAndConfig,
} from "./bridge";
import { EtcCanvasPlot } from "./EtcCanvasPlot";
import { AppStateSnapshot, ChannelLogEntry, FilterPreset } from "./types";

interface InstrumentQuickChip {
  id: string;
  defaultCh: string;
  label: string;
  preset: FilterPreset;
  simDelayMs: number;
}

const INSTRUMENT_CHIPS: InstrumentQuickChip[] = [
  {
    id: "kick",
    defaultCh: "Ch 01",
    label: "Kick",
    preset: "KickBassAmp",
    simDelayMs: 38.4,
  },
  {
    id: "snare",
    defaultCh: "Ch 02",
    label: "Snare",
    preset: "SnarePercussion",
    simDelayMs: 39.0,
  },
  {
    id: "toms",
    defaultCh: "Ch 05",
    label: "Toms",
    preset: "SnarePercussion",
    simDelayMs: 38.8,
  },
  {
    id: "bass",
    defaultCh: "Ch 09",
    label: "Bass Cab",
    preset: "KickBassAmp",
    simDelayMs: 40.1,
  },
  {
    id: "gtr",
    defaultCh: "Ch 11",
    label: "Gtr Cab",
    preset: "GuitarCabKeys",
    simDelayMs: 20.35, // Negative delay example (-3.8 ms before PA)
  },
  {
    id: "brass",
    defaultCh: "Ch 14",
    label: "Brass",
    preset: "BrassHornsVox",
    simDelayMs: 34.1,
  },
];

const METER_SEGMENTS = 24;

export const App: React.FC = () => {
  const [snapshot, setSnapshot] = useState<AppStateSnapshot | null>(null);

  // Instrument & Channel inputs
  const [activeChipId, setActiveChipId] = useState<string>("snare");
  const [channelNumInput, setChannelNumInput] = useState<string>("Ch 02");
  const [instrumentLabel, setInstrumentLabel] = useState<string>("Snare");

  // Trigger visual flash state, 2.0s multi-hit acquisition window, & auto-save option
  const [transientFlash, setTransientFlash] = useState<boolean>(false);
  const [isAcquiringWindow, setIsAcquiringWindow] = useState<boolean>(false);
  const [acquiredHitCount, setAcquiredHitCount] = useState<number>(0);
  const [windowProgressPct, setWindowProgressPct] = useState<number>(0);
  const [lockedConfidenceFlash, setLockedConfidenceFlash] =
    useState<boolean>(false);
  const [autoSaveOnHit, setAutoSaveOnHit] = useState<boolean>(false);
  const [updatedRowFlashId, setUpdatedRowFlashId] = useState<string | null>(
    null
  );
  const acquisitionIntervalRef = useRef<number | null>(null);

  // High-Frame-Rate (60 FPS) Real-Time Input Metering State & Direct DOM Refs
  // Decoupled from React render cycles via requestAnimationFrame:
  // - Zero-latency instantaneous rise (< 1 ms attack)
  // - Exponential 300 ms release / falloff time
  // - 80-100 ms (90 ms) sliding-window RMS underlay
  // - Peak-hold ticks with 1.5-second decay
  // - Latching CLIP indicator at -0.5 dBFS
  const in1SegRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const in2SegRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const in1DbTextRef = useRef<HTMLSpanElement | null>(null);
  const in2DbTextRef = useRef<HTMLSpanElement | null>(null);
  const in1ClipBtnRef = useRef<HTMLButtonElement | null>(null);
  const in2ClipBtnRef = useRef<HTMLButtonElement | null>(null);

  const meterPhysicsRef = useRef({
    in1DisplayPeakDb: -60.0,
    in2DisplayPeakDb: -60.0,
    in1DisplayRmsDb: -60.0,
    in2DisplayRmsDb: -60.0,
    in1PeakHoldDb: -60.0,
    in2PeakHoldDb: -60.0,
    in1PeakHoldTime: 0,
    in2PeakHoldTime: 0,
    in1ClipLatched: false,
    in2ClipLatched: false,
    rawIn1PeakDb: -60.0,
    rawIn2PeakDb: -60.0,
    rawIn1RmsDb: -60.0,
    rawIn2RmsDb: -60.0,
  });

  // Collapsible Impulse Response Drawer (hidden by default)
  const [showImpulseResponse, setShowImpulseResponse] =
    useState<boolean>(false);
  const [copyFeedback, setCopyFeedback] = useState<boolean>(false);

  useEffect(() => {
    fetchAppSnapshot().then((data) => {
      setSnapshot(data);
      const m = meterPhysicsRef.current;
      m.rawIn1PeakDb = data.meters.in1_meas_dbfs;
      m.rawIn2PeakDb = data.meters.in2_ref_dbfs;
      m.rawIn1RmsDb = data.meters.in1_rms_dbfs ?? -60.0;
      m.rawIn2RmsDb = data.meters.in2_rms_dbfs ?? -60.0;
      m.in1ClipLatched = data.meters.in1_clipping;
      m.in2ClipLatched = data.meters.in2_clipping;
    });
    const refreshTimer = window.setTimeout(() => {
      fetchAppSnapshot()
        .then((refreshed) => setSnapshot(refreshed))
        .catch(() => {});
    }, 450);
    return () => window.clearTimeout(refreshTimer);
  }, []);

  // 60 FPS requestAnimationFrame Real-Time Meter Render Loop:
  // Reads lock-free atomic meter values from the CoreAudio/ASIO thread and applies:
  // - < 1 ms instantaneous attack
  // - 300 ms exponential release falloff
  // - 1.5s peak-hold tick decay
  // - -0.5 dBFS latching CLIP indicator
  useEffect(() => {
    let rafId = 0;
    let isMounted = true;
    let ipcInFlight = false;
    let lastPerf = performance.now();

    const applyChannelDom = (
      segNodes: Array<HTMLSpanElement | null>,
      dbNode: HTMLSpanElement | null,
      clipBtn: HTMLButtonElement | null,
      peakDb: number,
      rmsDb: number,
      holdDb: number,
      clipLatched: boolean
    ) => {
      const normPeak = Math.max(0, Math.min(1, (peakDb + 60.0) / 60.0));
      const normRms = Math.max(0, Math.min(1, (rmsDb + 60.0) / 60.0));
      const activePeakSegs = Math.round(normPeak * METER_SEGMENTS);
      const activeRmsSegs = Math.round(normRms * METER_SEGMENTS);
      const normHold = Math.max(0, Math.min(1, (holdDb + 60.0) / 60.0));
      const holdSegIdx =
        holdDb > -59.5
          ? Math.min(
              METER_SEGMENTS - 1,
              Math.max(0, Math.floor(normHold * METER_SEGMENTS))
            )
          : -1;

      for (let idx = 0; idx < METER_SEGMENTS; idx++) {
        const seg = segNodes[idx];
        if (!seg) continue;
        const isLit = idx < activePeakSegs;
        const isRmsCore = idx < activeRmsSegs;
        const isPeakHold = idx === holdSegIdx;

        let zoneClass = "zone-green";
        if (idx >= METER_SEGMENTS - 2) {
          zoneClass = "zone-red";
        } else if (idx >= Math.floor(METER_SEGMENTS * 0.78)) {
          zoneClass = "zone-amber";
        }

        seg.className = `meter-seg ${zoneClass}${isLit ? " lit" : ""}${
          isRmsCore ? " rms-core" : ""
        }${isPeakHold ? " peak-hold-seg" : ""}`;
      }

      if (dbNode) {
        dbNode.innerHTML = `${peakDb.toFixed(1)} <small>dB</small>`;
      }

      if (clipBtn) {
        if (clipLatched) {
          clipBtn.classList.add("latched");
          clipBtn.title =
            "Converter Clipping Latched (>= -0.5 dBFS)! Click to reset.";
        } else {
          clipBtn.classList.remove("latched");
          clipBtn.title = "CLIP Indicator (Latches at -0.5 dBFS)";
        }
      }
    };

    const renderFrame = (nowPerf: number) => {
      if (!isMounted) return;

      const dtSec = Math.min(0.1, Math.max(0.0005, (nowPerf - lastPerf) / 1000.0));
      lastPerf = nowPerf;

      // Poll lock-free atomic meter registers from backend (non-blocking)
      if (!ipcInFlight) {
        ipcInFlight = true;
        fetchLiveInputMeters()
          .then((live) => {
            if (!isMounted) return;
            const m = meterPhysicsRef.current;
            m.rawIn1PeakDb = live.in1_meas_dbfs;
            m.rawIn2PeakDb = live.in2_ref_dbfs;
            m.rawIn1RmsDb = live.in1_rms_dbfs ?? -60.0;
            m.rawIn2RmsDb = live.in2_rms_dbfs ?? -60.0;
            if (live.in1_clipping || live.in1_meas_dbfs >= -0.5) {
              m.in1ClipLatched = true;
            }
            if (live.in2_clipping || live.in2_ref_dbfs >= -0.5) {
              m.in2ClipLatched = true;
            }
          })
          .catch(() => {})
          .finally(() => {
            ipcInFlight = false;
          });
      }

      const m = meterPhysicsRef.current;
      // Exponential 300 ms release coefficient: exp(-dt / 0.300)
      const releaseCoeff = Math.exp(-dtSec / 0.3);

      // --- Channel 1 (In 1: FOH Mic) Ballistics ---
      if (m.rawIn1PeakDb >= m.in1DisplayPeakDb) {
        // Zero-latency instantaneous rise (< 1 ms attack)
        m.in1DisplayPeakDb = m.rawIn1PeakDb;
      } else {
        // Exponential 300 ms release falloff
        m.in1DisplayPeakDb = Math.max(
          -60.0,
          m.rawIn1PeakDb + (m.in1DisplayPeakDb - m.rawIn1PeakDb) * releaseCoeff
        );
      }

      if (m.rawIn1RmsDb >= m.in1DisplayRmsDb) {
        m.in1DisplayRmsDb = m.rawIn1RmsDb;
      } else {
        m.in1DisplayRmsDb = Math.max(
          -60.0,
          m.rawIn1RmsDb + (m.in1DisplayRmsDb - m.rawIn1RmsDb) * releaseCoeff
        );
      }

      // 1.5-second (1500 ms) Peak-Hold tick with exponential decay after hold expires
      if (m.in1DisplayPeakDb >= m.in1PeakHoldDb) {
        m.in1PeakHoldDb = m.in1DisplayPeakDb;
        m.in1PeakHoldTime = nowPerf;
      } else if (nowPerf - m.in1PeakHoldTime >= 1500.0) {
        m.in1PeakHoldDb = Math.max(
          m.in1DisplayPeakDb,
          m.in1DisplayPeakDb +
            (m.in1PeakHoldDb - m.in1DisplayPeakDb) * releaseCoeff
        );
      }

      if (m.in1DisplayPeakDb >= -0.5) {
        m.in1ClipLatched = true;
      }

      // --- Channel 2 (In 2: Console Solo Ref) Ballistics ---
      if (m.rawIn2PeakDb >= m.in2DisplayPeakDb) {
        m.in2DisplayPeakDb = m.rawIn2PeakDb;
      } else {
        m.in2DisplayPeakDb = Math.max(
          -60.0,
          m.rawIn2PeakDb + (m.in2DisplayPeakDb - m.rawIn2PeakDb) * releaseCoeff
        );
      }

      if (m.rawIn2RmsDb >= m.in2DisplayRmsDb) {
        m.in2DisplayRmsDb = m.rawIn2RmsDb;
      } else {
        m.in2DisplayRmsDb = Math.max(
          -60.0,
          m.rawIn2RmsDb + (m.in2DisplayRmsDb - m.rawIn2RmsDb) * releaseCoeff
        );
      }

      if (m.in2DisplayPeakDb >= m.in2PeakHoldDb) {
        m.in2PeakHoldDb = m.in2DisplayPeakDb;
        m.in2PeakHoldTime = nowPerf;
      } else if (nowPerf - m.in2PeakHoldTime >= 1500.0) {
        m.in2PeakHoldDb = Math.max(
          m.in2DisplayPeakDb,
          m.in2DisplayPeakDb +
            (m.in2PeakHoldDb - m.in2DisplayPeakDb) * releaseCoeff
        );
      }

      if (m.in2DisplayPeakDb >= -0.5) {
        m.in2ClipLatched = true;
      }

      applyChannelDom(
        in1SegRefs.current,
        in1DbTextRef.current,
        in1ClipBtnRef.current,
        m.in1DisplayPeakDb,
        m.in1DisplayRmsDb,
        m.in1PeakHoldDb,
        m.in1ClipLatched
      );
      applyChannelDom(
        in2SegRefs.current,
        in2DbTextRef.current,
        in2ClipBtnRef.current,
        m.in2DisplayPeakDb,
        m.in2DisplayRmsDb,
        m.in2PeakHoldDb,
        m.in2ClipLatched
      );

      rafId = window.requestAnimationFrame(renderFrame);
    };

    rafId = window.requestAnimationFrame(renderFrame);
    return () => {
      isMounted = false;
      window.cancelAnimationFrame(rafId);
    };
  }, []);

  const handleClearClip = (channel: 1 | 2) => {
    if (channel === 1) {
      meterPhysicsRef.current.in1ClipLatched = false;
    } else {
      meterPhysicsRef.current.in2ClipLatched = false;
    }
    clearInputClipLatch(channel).catch(() => {});
  };

  const spikeTransientMeters = (peak1Db: number, peak2Db: number) => {
    // Only inject synthetic transient peaks when a Virtual Simulator device is selected
    if (snapshot && !snapshot.active_device_id.startsWith("sim_")) {
      return;
    }
    const nowPerf = performance.now();
    const m = meterPhysicsRef.current;
    m.rawIn1PeakDb = peak1Db;
    m.rawIn2PeakDb = peak2Db;
    m.rawIn1RmsDb = Math.max(-60.0, peak1Db - 4.5);
    m.rawIn2RmsDb = Math.max(-60.0, peak2Db - 4.5);
    m.in1DisplayPeakDb = Math.max(m.in1DisplayPeakDb, peak1Db);
    m.in2DisplayPeakDb = Math.max(m.in2DisplayPeakDb, peak2Db);
    if (peak1Db >= m.in1PeakHoldDb) {
      m.in1PeakHoldDb = peak1Db;
      m.in1PeakHoldTime = nowPerf;
    }
    if (peak2Db >= m.in2PeakHoldDb) {
      m.in2PeakHoldDb = peak2Db;
      m.in2PeakHoldTime = nowPerf;
    }
    if (peak1Db >= -0.5) m.in1ClipLatched = true;
    if (peak2Db >= -0.5) m.in2ClipLatched = true;
    injectBrowserTransientPeak(peak1Db, peak2Db);
  };

  if (!snapshot) {
    return (
      <div className="foh-loading">Initializing TimeAligner Audio Engine...</div>
    );
  }

  const { config, latest_backline_result } = snapshot;
  const isPaCalibrated = config.t_pa_baseline_ms !== null;
  const tPaMs = config.t_pa_baseline_ms ?? 24.15;

  const triggerGreenFlash = () => {
    setTransientFlash(true);
    setLockedConfidenceFlash(true);
    window.setTimeout(() => {
      setTransientFlash(false);
    }, 650);
    window.setTimeout(() => {
      setLockedConfidenceFlash(false);
    }, 2400);
  };

  const runMultiHitAcquisitionWindow = (
    targetMs: number,
    scenario: string,
    onLockedCallback?: (nextSnap: AppStateSnapshot) => Promise<void>
  ) => {
    if (acquisitionIntervalRef.current) {
      window.clearInterval(acquisitionIntervalRef.current);
    }

    if (scenario === "low_snr_noisy") {
      setIsAcquiringWindow(false);
      spikeTransientMeters(-34.5, -31.0);
      triggerBacklineCapture(targetMs, scenario).then((next) => {
        setSnapshot(next);
      });
      return;
    }

    setIsAcquiringWindow(true);
    setLockedConfidenceFlash(false);
    setAcquiredHitCount(1);
    setWindowProgressPct(6);
    spikeTransientMeters(-4.8, -2.5);

    const startTime = Date.now();
    const durationMs = 2000;
    let hit2Fired = false;
    let hit3Fired = false;

    acquisitionIntervalRef.current = window.setInterval(async () => {
      const elapsed = Date.now() - startTime;
      const pct = Math.min(100, Math.round((elapsed / durationMs) * 100));
      setWindowProgressPct(pct);

      if (!hit2Fired && elapsed >= 620) {
        hit2Fired = true;
        setAcquiredHitCount(2);
        spikeTransientMeters(-4.3, -2.1);
      }
      if (!hit3Fired && elapsed >= 1320) {
        hit3Fired = true;
        setAcquiredHitCount(3);
        spikeTransientMeters(-4.5, -2.3);
      }

      if (elapsed >= durationMs) {
        if (acquisitionIntervalRef.current) {
          window.clearInterval(acquisitionIntervalRef.current);
          acquisitionIntervalRef.current = null;
        }
        setIsAcquiringWindow(false);
        setWindowProgressPct(100);
        const next = await triggerBacklineCapture(targetMs, scenario);
        setSnapshot(next);
        if (next.latest_backline_result?.valid_lock) {
          triggerGreenFlash();
          if (onLockedCallback) {
            await onLockedCallback(next);
          }
        }
      }
    }, 45);
  };

  // --- Handlers ---

  const handleCalibratePa = async () => {
    spikeTransientMeters(-4.2, -2.8);
    const next = await triggerPaCalibration(24.15, false);
    setSnapshot(next);
    triggerGreenFlash();
  };

  const handleResetPa = async () => {
    const next = await resetPaCalibration();
    setSnapshot(next);
  };

  const handleDeviceChange = async (deviceId: string) => {
    const next = await selectAudioDevice(deviceId);
    setSnapshot(next);
    // Re-sync snapshot shortly after device thread opens so actual stream channel count / errors appear
    window.setTimeout(() => {
      fetchAppSnapshot()
        .then((refreshed) => setSnapshot(refreshed))
        .catch(() => {});
    }, 350);
  };

  const handleChannelRoutingChange = async (
    nextMeasCh: number,
    nextRefCh: number
  ) => {
    const m = meterPhysicsRef.current;
    m.in1DisplayPeakDb = -60.0;
    m.in2DisplayPeakDb = -60.0;
    m.in1DisplayRmsDb = -60.0;
    m.in2DisplayRmsDb = -60.0;
    m.in1PeakHoldDb = -60.0;
    m.in2PeakHoldDb = -60.0;
    m.in1ClipLatched = false;
    m.in2ClipLatched = false;
    const next = await selectInputChannels(nextMeasCh, nextRefCh);
    setSnapshot(next);
  };

  const handleSampleRateToggle = async (rateHz: number) => {
    const targetDevId = rateHz === 96000 ? "sim_96k" : "sim_48k";
    const next = await selectAudioDevice(targetDevId);
    setSnapshot(next);
  };

  const handleTempChange = async (tempC: number) => {
    if (!Number.isFinite(tempC)) return;
    const next = await updateEnvironmentAndConfig(
      tempC,
      config.filter_preset,
      config.capture_mode,
      config.console_offset_ms,
      config.t_pa_baseline_ms
    );
    setSnapshot(next);
  };

  const handleSelectChip = async (chip: InstrumentQuickChip) => {
    setActiveChipId(chip.id);
    setChannelNumInput(chip.defaultCh);
    setInstrumentLabel(chip.label);
    const updatedCfg = await updateEnvironmentAndConfig(
      config.temp_celsius,
      chip.preset,
      config.capture_mode,
      config.console_offset_ms,
      config.t_pa_baseline_ms
    );
    setSnapshot(updatedCfg);
    const scenario =
      chip.simDelayMs < tPaMs ? "negative_delta_acoustic_leads" : "standard";
    runMultiHitAcquisitionWindow(
      chip.simDelayMs,
      scenario,
      async () => {
        if (autoSaveOnHit) {
          await commitSaveToLog(chip.defaultCh, chip.label);
        }
      }
    );
  };

  const handleCaptureHit = async (
    overrideDelayMs?: number,
    overrideScenario?: string
  ) => {
    if (!isPaCalibrated) return;
    const activeChip =
      INSTRUMENT_CHIPS.find((c) => c.id === activeChipId) ??
      INSTRUMENT_CHIPS[1];
    const targetMs =
      overrideDelayMs ??
      activeChip.simDelayMs + (Math.random() * 0.14 - 0.07);
    const scenario =
      overrideScenario ??
      (targetMs < tPaMs ? "negative_delta_acoustic_leads" : "standard");

    runMultiHitAcquisitionWindow(targetMs, scenario, async () => {
      if (autoSaveOnHit) {
        await commitSaveToLog(
          channelNumInput.trim() || activeChip.defaultCh,
          instrumentLabel.trim() || activeChip.label
        );
      }
    });
  };

  const commitSaveToLog = async (chStr: string, labelStr: string) => {
    const now = new Date().toTimeString().slice(0, 8);
    const next = await saveReadingToLog(chStr, labelStr, now);
    setSnapshot(next);

    const matchedRow = next.channel_log.find(
      (r) =>
        r.channel_number.trim().toLowerCase() === chStr.toLowerCase() ||
        r.label.trim().toLowerCase() === labelStr.toLowerCase()
    );
    if (matchedRow) {
      setUpdatedRowFlashId(matchedRow.id);
      window.setTimeout(() => setUpdatedRowFlashId(null), 900);
    }
  };

  const handleSaveToLog = async () => {
    if (!isPaCalibrated || !latest_backline_result || isAcquiringWindow) return;
    await commitSaveToLog(
      channelNumInput.trim() || "Ch --",
      instrumentLabel.trim() || "Instrument"
    );
  };

  const handleSelectLogRowForRemeasure = async (entry: ChannelLogEntry) => {
    setChannelNumInput(entry.channel_number);
    setInstrumentLabel(entry.label);
    const matchingChip = INSTRUMENT_CHIPS.find(
      (c) => c.label.toLowerCase() === entry.label.toLowerCase()
    );
    if (matchingChip) {
      setActiveChipId(matchingChip.id);
    }
    if (!isPaCalibrated) return;

    const jitter = Math.random() * 0.14 - 0.07;
    const targetMs = entry.t_acoustic_ms + jitter;
    const scenario =
      targetMs < tPaMs ? "negative_delta_acoustic_leads" : "standard";

    runMultiHitAcquisitionWindow(targetMs, scenario, async () => {
      await commitSaveToLog(entry.channel_number, entry.label);
    });
  };

  const handleDeleteRow = async (id: string) => {
    const next = await removeChannelLogEntry(id);
    setSnapshot(next);
  };

  const handleManualPeakSelect = async (clickedTimeMs: number) => {
    if (!isPaCalibrated || isAcquiringWindow) return;
    const chStr = channelNumInput.trim();
    const lblStr = instrumentLabel.trim();
    const next = await overrideAcousticPeak(clickedTimeMs, chStr, lblStr);
    setSnapshot(next);
    triggerGreenFlash();

    const matchedRow = next.channel_log.find(
      (r) =>
        (chStr.length > 0 &&
          r.channel_number.trim().toLowerCase() === chStr.toLowerCase()) ||
        (lblStr.length > 0 &&
          r.label.trim().toLowerCase() === lblStr.toLowerCase())
    );
    if (matchedRow) {
      setUpdatedRowFlashId(matchedRow.id);
      window.setTimeout(() => setUpdatedRowFlashId(null), 900);
    }
  };

  const handleClearAll = async () => {
    const next = await clearAllChannelLog();
    setSnapshot(next);
  };

  const handleExportOrCopyText = async () => {
    const header = `TIMEALIGNER — FOH CONSOLE DELAY CHEAT SHEET (PA Baseline: ${tPaMs.toFixed(
      1
    )} ms | Temp: ${config.temp_celsius.toFixed(0)}°C)`;
    const lines = snapshot.channel_log.map((r) => {
      const sign = r.delta_t_ms >= 0 ? "+" : "";
      return `${r.channel_number.padEnd(7)} | ${r.label.padEnd(
        20
      )} | ${sign}${r.delta_t_ms.toFixed(1)} ms  (${
        r.distance_meters >= 0 ? "+" : ""
      }${r.distance_meters.toFixed(2)} m)`;
    });
    const textOut = [header, "-".repeat(60), ...lines].join("\n");

    try {
      await navigator.clipboard.writeText(textOut);
      setCopyFeedback(true);
      window.setTimeout(() => setCopyFeedback(false), 1800);
    } catch {
      const blob = new Blob([textOut], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "FOH_Console_Delay_Sheet.txt";
      a.click();
      URL.revokeObjectURL(url);
    }
  };

  const deltaMs = latest_backline_result?.delta_t_ms ?? 14.8;
  const deltaMeters = latest_backline_result?.delta_meters ?? 5.1;
  const isNegativeDelay = deltaMs < 0;
  const isLowSnrConfidence =
    latest_backline_result !== null &&
    (!latest_backline_result.valid_lock || latest_backline_result.snr_db < 10.0);

  const activeMaxInputChannels = Math.max(
    1,
    snapshot.active_input_channel_count ||
      snapshot.available_devices.find((d) => d.id === snapshot.active_device_id)
        ?.max_input_channels ||
      2
  );
  const measInputChannel = Math.min(
    activeMaxInputChannels,
    Math.max(1, snapshot.meas_input_channel || 1)
  );
  const refInputChannel = Math.min(
    activeMaxInputChannels,
    Math.max(
      1,
      snapshot.ref_input_channel || (activeMaxInputChannels >= 2 ? 2 : 1)
    )
  );

  // Helper to render a 24-segment True Peak + 90ms RMS Meter (-60 dBFS to 0 dBFS)
  // Driven at 60 FPS via requestAnimationFrame DOM refs (<1 ms attack, 300 ms release, 1.5s Peak-Hold, -0.5 dBFS Latching CLIP)
  const renderSegmentedMeter = (
    label: string,
    selectedChannel: number,
    onChannelChange: (channel: number) => void,
    segRefs: React.MutableRefObject<Array<HTMLSpanElement | null>>,
    dbTextRef: React.MutableRefObject<HTMLSpanElement | null>,
    clipBtnRef: React.MutableRefObject<HTMLButtonElement | null>,
    onClearClip: () => void
  ) => {
    const canSelectChannel = activeMaxInputChannels > 1;
    return (
      <div className="seg-meter-row">
        <span className="seg-meter-label">{label}</span>

        <select
          className="meter-ch-select"
          value={selectedChannel}
          disabled={!canSelectChannel}
          onChange={(e) => onChannelChange(Number(e.target.value))}
          title={
            canSelectChannel
              ? `Select input channel for ${label} (1–${activeMaxInputChannels})`
              : "Only 1 input channel available on this device"
          }
        >
          {Array.from({ length: activeMaxInputChannels }, (_, i) => i + 1).map(
            (chNum) => (
              <option key={chNum} value={chNum}>
                Ch {chNum}
              </option>
            )
          )}
        </select>

        <div
          className="seg-meter-bar"
          title="60 FPS Real-Time True Peak & 90ms RMS Meter (<1 ms attack, 300 ms release, 1.5s Peak-Hold)"
        >
          {Array.from({ length: METER_SEGMENTS }).map((_, idx) => {
            let zoneClass = "zone-green";
            if (idx >= METER_SEGMENTS - 2) {
              zoneClass = "zone-red";
            } else if (idx >= Math.floor(METER_SEGMENTS * 0.78)) {
              zoneClass = "zone-amber";
            }

            return (
              <span
                key={idx}
                ref={(el) => {
                  segRefs.current[idx] = el;
                }}
                className={`meter-seg ${zoneClass}`}
              />
            );
          })}
        </div>

        <span ref={dbTextRef} className="seg-meter-db">
          -60.0 <small>dB</small>
        </span>

        <button
          ref={clipBtnRef}
          type="button"
          className="clip-latch-badge"
          onClick={onClearClip}
          title="CLIP Indicator (Latches at -0.5 dBFS, click to reset)"
        >
          CLIP
        </button>
      </div>
    );
  };

  return (
    <div className="foh-single-screen">
      {/* =================================================================
          LEFT PANEL (68% Width): Live Measurement & Workflow
          ================================================================= */}
      <section className="foh-left-panel">
        {/* 1. TOP AUDIO I/O & MULTI-SEGMENT METERING BAR */}
        <div className="io-metering-bar">
          <div className="io-config-col">
            <div className="io-top-brand-row">
              <span className="app-badge">TIMEALIGNER</span>
              <div className="sr-pill-group" title="Active Sample Rate">
                <button
                  type="button"
                  className={`sr-pill ${
                    config.sample_rate === 48000 ? "active" : ""
                  }`}
                  onClick={() => handleSampleRateToggle(48000)}
                >
                  48 kHz
                </button>
                <button
                  type="button"
                  className={`sr-pill ${
                    config.sample_rate === 96000 ? "active" : ""
                  }`}
                  onClick={() => handleSampleRateToggle(96000)}
                >
                  96 kHz
                </button>
              </div>
              <div className="compact-temp" title="Ambient Temperature (°C)">
                <span className="temp-label">TEMP</span>
                <input
                  type="number"
                  step="1"
                  min="-15"
                  max="50"
                  className="temp-input"
                  value={config.temp_celsius}
                  onChange={(e) => handleTempChange(parseFloat(e.target.value))}
                />
                <span className="temp-unit">°C</span>
              </div>
            </div>

            <select
              className="io-device-select"
              value={snapshot.active_device_id}
              onChange={(e) => handleDeviceChange(e.target.value)}
              title="Audio Interface Selector"
            >
              {snapshot.available_devices.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>

          <div className="io-segmented-meters-col">
            {renderSegmentedMeter(
              "FOH Mic",
              measInputChannel,
              (ch) => handleChannelRoutingChange(ch, refInputChannel),
              in1SegRefs,
              in1DbTextRef,
              in1ClipBtnRef,
              () => handleClearClip(1)
            )}
            {renderSegmentedMeter(
              "Solo Ref",
              refInputChannel,
              (ch) => handleChannelRoutingChange(measInputChannel, ch),
              in2SegRefs,
              in2DbTextRef,
              in2ClipBtnRef,
              () => handleClearClip(2)
            )}
          </div>
        </div>

        {snapshot.audio_error && (
          <div className="audio-error-banner">
            <strong>Audio Input Warning:</strong> {snapshot.audio_error}
          </div>
        )}

        {/* 2. PROMINENT PA BASELINE CARD (Operational Gatekeeper) */}
        {!isPaCalibrated ? (
          <div className="pa-baseline-card uncalibrated">
            <div className="pa-uncal-header">
              <span className="pa-warn-dot" />
              <span className="pa-uncal-title">
                PA BASELINE NOT CALIBRATED
              </span>
            </div>
            <div className="step1-guidance-banner">
              Step 1: Unmute PA. Send noise/pulse burst to calibrate FOH
              baseline.
            </div>
            <div className="pa-uncal-action">
              <button
                className="btn-calibrate-pa-hero"
                onClick={handleCalibratePa}
              >
                CALIBRATE PA BASELINE
              </button>
            </div>
          </div>
        ) : (
          <div className="pa-baseline-card locked">
            <div className="pa-locked-left">
              <span className="pa-locked-led" />
              <div>
                <div className="pa-locked-headline">
                  PA BASELINE:{" "}
                  <span className="pa-locked-ms">{tPaMs.toFixed(1)} ms</span>
                </div>
                <div className="pa-locked-sub">
                  Distance Equivalent:{" "}
                  <strong>
                    {((tPaMs * 0.001) * snapshot.speed_of_sound_mps).toFixed(2)}{" "}
                    m
                  </strong>{" "}
                  ({config.temp_celsius.toFixed(0)}°C •{" "}
                  {(config.sample_rate / 1000).toFixed(0)} kHz)
                </div>
              </div>
            </div>

            <div className="pa-locked-controls">
              <button
                className="btn-recalibrate-pa"
                onClick={handleCalibratePa}
                title="Re-measure PA Baseline"
              >
                ↻ Recalibrate
              </button>
              <button
                className="btn-unlock-pa"
                onClick={handleResetPa}
                title="Unlock / Return to State A"
              >
                ✕
              </button>
            </div>
          </div>
        )}

        {/* 3. LIVE INSTRUMENT ALIGNMENT AREA (Locked until PA Baseline is calibrated) */}
        <div
          className={`state-b-workflow ${
            !isPaCalibrated ? "disabled-lock" : ""
          }`}
        >
          {/* Instrument Quick-Select Chips & Custom Input */}
          <div className="instrument-selector-card">
            <div className="inst-top-row">
              <div className="section-header-inline">
                <span className="section-label">INSTRUMENT QUICK-SELECT</span>
                <span className="gate-hint-pill">
                  Ref (Ch {refInputChannel}) Gate: &gt; -36 dBFS • Min IR SNR:
                  +10 dB
                </span>
              </div>
              <div className="chip-row">
                {INSTRUMENT_CHIPS.map((chip) => (
                  <button
                    key={chip.id}
                    disabled={!isPaCalibrated}
                    className={`inst-chip ${
                      activeChipId === chip.id ? "active" : ""
                    }`}
                    onClick={() => handleSelectChip(chip)}
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="custom-channel-row">
              <input
                type="text"
                disabled={!isPaCalibrated}
                className="input-ch-num"
                value={channelNumInput}
                onChange={(e) => setChannelNumInput(e.target.value)}
                placeholder="Ch #"
              />
              <input
                type="text"
                disabled={!isPaCalibrated}
                className="input-inst-name"
                value={instrumentLabel}
                onChange={(e) => setInstrumentLabel(e.target.value)}
                placeholder="Custom Instrument Label (e.g., Snare, Gtr Cab, Brass)..."
              />
            </div>
          </div>

          {/* High-Visibility Amber Guidance Banner (Pure Acoustic Stage Bleed Workflow) */}
          <div className="step2-mute-pa-banner">
            <span className="step2-mute-icon">⚠</span>
            <span className="step2-mute-text">
              Step 2: Mute FOH PA. Solo channel on desk and hit the instrument
              on stage.
            </span>
          </div>

          {/* Dynamic Multi-Hit Transient Trigger & SNR Confidence Gate Banner */}
          <div className="trigger-gate-row">
            <button
              disabled={!isPaCalibrated || isAcquiringWindow}
              onClick={() => handleCaptureHit()}
              className={`trigger-status-box ${
                isAcquiringWindow ? "acquiring-active" : ""
              } ${transientFlash ? "flash-hit" : ""} ${
                isLowSnrConfidence ? "low-snr-state" : ""
              }`}
            >
              <div className="trigger-main-content">
                <span
                  className={`pulse-indicator ${
                    isAcquiringWindow ? "pulse-ring-active" : ""
                  }`}
                />
                <span className="trigger-text">
                  {isAcquiringWindow
                    ? `Measuring... [ ${
                        acquiredHitCount >= 1 ? "●" : "○"
                      } ${acquiredHitCount >= 2 ? "●" : "○"} ${
                        acquiredHitCount >= 3 ? "●" : "○"
                      } ] (Collecting 3-5 hits / 2s)`
                    : lockedConfidenceFlash
                    ? "Locked (Confidence: High) — Median Cluster Verified"
                    : "Listening for hit... [ ○ ○ ○ ] (3-5 hits / 2s Median Buffer)"}
                </span>
              </div>

              {isAcquiringWindow && (
                <div className="acquisition-progress-track">
                  <div
                    className="acquisition-progress-fill"
                    style={{ width: `${windowProgressPct}%` }}
                  />
                </div>
              )}
            </button>

            <button
              type="button"
              disabled={!isPaCalibrated || isAcquiringWindow}
              className={`btn-snr-test ${isLowSnrConfidence ? "active" : ""}`}
              onClick={() =>
                handleCaptureHit(
                  undefined,
                  isLowSnrConfidence ? "standard" : "low_snr_noisy"
                )
              }
              title="Simulate a weak/noisy hit (< +10 dB SNR) to verify the Low Confidence Gate"
            >
              {isLowSnrConfidence ? "↻ Clear Low-SNR Gate" : "Test Low SNR"}
            </button>
          </div>

          {/* Signal Too Low / Low Confidence Warning Badge when peak < +10 dB above noise floor */}
          {isLowSnrConfidence && (
            <div className="low-confidence-banner">
              <span className="low-conf-badge">
                ⚠ SIGNAL TOO LOW / LOW CONFIDENCE
              </span>
              <span className="low-conf-text">
                Cross-correlation peak is only +
                {latest_backline_result?.snr_db.toFixed(1)} dB above noise floor
                (&lt; +10 dB required). Raise mic/solo gain or hit harder.
              </span>
            </div>
          )}

          {/* Large Primary Delay Readout (+XX.X ms Green / -XX.X ms Bright Red) */}
          <div
            className={`primary-delay-display ${
              isAcquiringWindow
                ? "acquiring-dim"
                : isLowSnrConfidence
                ? "low-confidence-dim"
                : isNegativeDelay
                ? "negative-red"
                : "positive-green"
            } ${transientFlash ? "display-flash" : ""}`}
          >
            <div className="delay-caption">
              {isAcquiringWindow
                ? "COLLECTING MULTI-HIT MEDIAN CLUSTER (2.0s WINDOW)..."
                : isNegativeDelay
                ? "⚠ ACOUSTIC WAVEFRONT ARRIVES BEFORE PA (NEGATIVE DELAY)"
                : "RECOMMENDED CONSOLE CHANNEL INPUT DELAY"}
            </div>
            <div
              className={`delay-hero-value ${
                isNegativeDelay ? "text-red" : "text-green"
              }`}
            >
              {deltaMs >= 0 ? "+" : ""}
              {deltaMs.toFixed(1)} <span className="unit-ms">ms</span>
            </div>
            <div className="distance-sub-value">
              {deltaMeters >= 0 ? "+" : ""}
              {deltaMeters.toFixed(2)} m
            </div>

            {!isAcquiringWindow &&
              !isLowSnrConfidence &&
              latest_backline_result && (
                <div
                  className={`median-lock-pill ${
                    lockedConfidenceFlash ? "flash-confirm" : ""
                  }`}
                >
                  <span className="lock-check">✓</span>
                  <span>
                    Locked (Confidence: High) • Median of{" "}
                    {latest_backline_result.accepted_hit_arrivals_ms?.length ??
                      3}
                    /{latest_backline_result.raw_hit_arrivals_ms?.length ?? 3}{" "}
                    hits
                    {(latest_backline_result.rejected_outlier_arrivals_ms
                      ?.length ?? 0) > 0
                      ? ` (${latest_backline_result.rejected_outlier_arrivals_ms.length} outlier > ±1.5 ms rejected)`
                      : ` (±${(
                          (latest_backline_result.cluster_spread_ms ?? 0.04) *
                          0.5
                        ).toFixed(2)} ms cluster)`}
                  </span>
                </div>
              )}
          </div>

          {/* Action Button: Prominent [ SAVE TO LOG ] + [ Auto-save on trigger ] toggle switch */}
          <div className="capture-actions-row">
            <button
              disabled={!isPaCalibrated || isLowSnrConfidence}
              className="btn-save-to-log"
              onClick={handleSaveToLog}
            >
              SAVE TO LOG
            </button>
            <label className="autosave-switch-label">
              <input
                type="checkbox"
                disabled={!isPaCalibrated}
                checked={autoSaveOnHit}
                onChange={(e) => setAutoSaveOnHit(e.target.checked)}
              />
              <span className="switch-slider" />
              <span className="switch-text">Auto-save on trigger</span>
            </label>
          </div>

          {/* Collapsible Impulse Response Drawer (Hidden by Default) */}
          <div className="waveform-drawer-wrap">
            <button
              disabled={!isPaCalibrated}
              className="btn-waveform-toggle"
              onClick={() => setShowImpulseResponse((prev) => !prev)}
            >
              {showImpulseResponse
                ? "▾ Hide Impulse Response (Click waveform to manually snap peak)"
                : "▸ Show Impulse Response"}
            </button>

            {showImpulseResponse && latest_backline_result && (
              <div className="waveform-drawer-body">
                <EtcCanvasPlot
                  etcDb={latest_backline_result.etc_db}
                  etcTimeMs={latest_backline_result.etc_time_ms}
                  tPaMs={tPaMs}
                  tAcousticMs={latest_backline_result.arrival_ms}
                  globalMaxMs={latest_backline_result.global_max_ms}
                  paBleedDetectedMs={
                    latest_backline_result.pa_bleed_detected_at_ms
                  }
                  rejectedReflections={
                    latest_backline_result.rejected_reflections
                  }
                  onManualPeakSelect={handleManualPeakSelect}
                  isStep1={false}
                  height={150}
                />
              </div>
            )}
          </div>
        </div>
      </section>

      {/* =================================================================
          RIGHT PANEL (32% Width): Streamlined Console Delay Cheat Sheet
          ================================================================= */}
      <aside className="foh-right-sidebar">
        <div className="sidebar-header">
          <div>
            <h2 className="sidebar-title">CONSOLE DELAY CHEAT SHEET</h2>
            <div className="sidebar-sub">
              Click any row to re-measure &amp; update in-place
            </div>
          </div>
          <span className="sidebar-count">{snapshot.channel_log.length}</span>
        </div>

        <div className="sidebar-table-wrap">
          {snapshot.channel_log.length === 0 ? (
            <div className="empty-log-state">
              No channels logged yet.
              <br />
              Capture an instrument and click <strong>SAVE TO LOG</strong>.
            </div>
          ) : (
            <table className="sidebar-table">
              <thead>
                <tr>
                  <th>CH / INSTRUMENT</th>
                  <th>DELAY</th>
                  <th>DIST</th>
                  <th style={{ textAlign: "right" }}></th>
                </tr>
              </thead>
              <tbody>
                {snapshot.channel_log.map((entry) => {
                  const neg = entry.delta_t_ms < 0;
                  const isFlashing = updatedRowFlashId === entry.id;
                  return (
                    <tr
                      key={entry.id}
                      className={isFlashing ? "row-updated-flash" : ""}
                      onClick={() => handleSelectLogRowForRemeasure(entry)}
                      title="Click to select or re-measure this channel"
                    >
                      <td className="col-ch-inst">
                        <span className="ch-tag">{entry.channel_number}</span>
                        <span className="inst-name">{entry.label}</span>
                      </td>
                      <td className="col-delay">
                        <span
                          className={`delay-badge ${
                            neg ? "badge-red" : "badge-green"
                          }`}
                        >
                          {entry.delta_t_ms >= 0 ? "+" : ""}
                          {entry.delta_t_ms.toFixed(1)} ms
                        </span>
                      </td>
                      <td className="col-dist">
                        {entry.distance_meters >= 0 ? "+" : ""}
                        {entry.distance_meters.toFixed(1)} m
                      </td>
                      <td
                        className="col-del"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          className="btn-row-del"
                          onClick={() => handleDeleteRow(entry.id)}
                          title="Delete row"
                        >
                          ✕
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {/* Pinned Bottom Actions: [ Export / Copy Text ] and [ Clear All ] */}
        <footer className="sidebar-footer">
          <button
            className="btn-export-copy"
            disabled={snapshot.channel_log.length === 0}
            onClick={handleExportOrCopyText}
          >
            {copyFeedback ? "✓ COPIED!" : "EXPORT / COPY TEXT"}
          </button>
          <button
            className="btn-clear-all"
            disabled={snapshot.channel_log.length === 0}
            onClick={handleClearAll}
          >
            CLEAR ALL
          </button>
        </footer>
      </aside>
    </div>
  );
};
