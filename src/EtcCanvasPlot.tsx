import React, { useEffect, useRef, useState } from "react";
import { RejectedReflectionPeak } from "./types";

interface EtcCanvasPlotProps {
  etcDb: number[];
  etcTimeMs: number[];
  tPaMs: number | null;
  tAcousticMs: number | null;
  globalMaxMs?: number | null;
  paBleedDetectedMs: number | null;
  rejectedReflections?: RejectedReflectionPeak[];
  onManualPeakSelect?: (clickedTimeMs: number) => void;
  isStep1: boolean;
  height?: number;
}

const PAD_LEFT = 48;
const PAD_RIGHT = 18;
const PAD_TOP = 26;
const PAD_BOTTOM = 28;
const DEFAULT_MAX_TIME_MS = 85.0;

export const EtcCanvasPlot: React.FC<EtcCanvasPlotProps> = ({
  etcDb,
  etcTimeMs,
  tPaMs,
  tAcousticMs,
  globalMaxMs = null,
  paBleedDetectedMs,
  rejectedReflections = [],
  onManualPeakSelect,
  isStep1,
  height = 240,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverTimeMs, setHoverTimeMs] = useState<number | null>(null);

  const maxTimeMs =
    etcTimeMs.length > 0
      ? Math.max(20.0, Math.round(etcTimeMs[etcTimeMs.length - 1]))
      : DEFAULT_MAX_TIME_MS;

  const clientXToTimeMs = (clientX: number): number | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(400, rect.width);
    const plotW = width - PAD_LEFT - PAD_RIGHT;
    const relX = clientX - rect.left - PAD_LEFT;
    if (relX < 0 || relX > plotW) return null;
    return Math.max(0.1, Math.min(maxTimeMs, (relX / plotW) * maxTimeMs));
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onManualPeakSelect) return;
    setHoverTimeMs(clientXToTimeMs(e.clientX));
  };

  const handleMouseLeave = () => {
    setHoverTimeMs(null);
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onManualPeakSelect) return;
    const clickedMs = clientXToTimeMs(e.clientX);
    if (clickedMs !== null) {
      onManualPeakSelect(clickedMs);
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(400, rect.width);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Clear with FOH dark background
    ctx.fillStyle = "#080A0F";
    ctx.fillRect(0, 0, width, height);

    const plotW = width - PAD_LEFT - PAD_RIGHT;
    const plotH = height - PAD_TOP - PAD_BOTTOM;
    const minDb = -60.0;
    const maxDb = 0.0;

    // Exact shared X-axis coordinate mapping for grid lines, waveform points, vertical markers, and pill boxes
    const timeToX = (tMs: number) =>
      PAD_LEFT + Math.max(0, Math.min(1, tMs / maxTimeMs)) * plotW;
    const dbToY = (db: number) =>
      PAD_TOP +
      (1.0 - Math.max(0, Math.min(1, (db - minDb) / (maxDb - minDb)))) * plotH;

    // Helper: Draw a floating pill box strictly anchored & centered on exact X-coordinate `anchorX`
    const drawAnchoredPill = (
      anchorX: number,
      pillTopY: number,
      text: string,
      borderColor: string,
      bgColor: string,
      textColor: string
    ) => {
      ctx.font = "bold 10px 'JetBrains Mono', 'SF Mono', monospace";
      const pillW = ctx.measureText(text).width + 12;
      const pillH = 18;
      const minX = PAD_LEFT + 2;
      const maxX = width - PAD_RIGHT - pillW - 2;
      const pillX = Math.max(minX, Math.min(maxX, anchorX - pillW * 0.5));

      // Draw pointer triangle at exact `anchorX` connecting pill box to vertical marker line
      ctx.fillStyle = borderColor;
      ctx.beginPath();
      ctx.moveTo(anchorX - 4, pillTopY + pillH);
      ctx.lineTo(anchorX + 4, pillTopY + pillH);
      ctx.lineTo(anchorX, pillTopY + pillH + 4);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = bgColor;
      ctx.fillRect(pillX, pillTopY, pillW, pillH);
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1.1;
      ctx.strokeRect(pillX, pillTopY, pillW, pillH);

      ctx.fillStyle = textColor;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, pillX + pillW * 0.5, pillTopY + pillH * 0.5);
    };

    // Horizontal dB grid lines
    const dbTicks = [0, -12, -24, -36, -48, -60];
    ctx.font = "10.5px 'JetBrains Mono', 'SF Mono', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (const db of dbTicks) {
      const y = dbToY(db);
      ctx.strokeStyle = db === -12 ? "#1E293B" : "#131924";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, y);
      ctx.lineTo(width - PAD_RIGHT, y);
      ctx.stroke();

      ctx.fillStyle = "#64748B";
      ctx.fillText(`${db} dB`, PAD_LEFT - 8, y);
    }

    // Vertical time grid lines (every 10 ms)
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let t = 0; t <= maxTimeMs; t += 10) {
      const x = timeToX(t);
      ctx.strokeStyle = "#131924";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, PAD_TOP);
      ctx.lineTo(x, height - PAD_BOTTOM);
      ctx.stroke();

      ctx.fillStyle = "#64748B";
      ctx.fillText(`${t} ms`, x, height - PAD_BOTTOM + 7);
    }

    // Shade the delta_t span between t_PA and t_direct in Step 2
    if (!isStep1 && tPaMs !== null && tAcousticMs !== null) {
      const xPa = timeToX(tPaMs);
      const xAc = timeToX(tAcousticMs);
      const leftX = Math.min(xPa, xAc);
      const spanW = Math.abs(xAc - xPa);
      const deltaMs = tAcousticMs - tPaMs;

      ctx.fillStyle =
        deltaMs >= 0
          ? "rgba(0, 230, 118, 0.08)"
          : "rgba(255, 82, 82, 0.10)";
      ctx.fillRect(leftX, PAD_TOP, spanW, plotH);

      // Horizontal Dimension Arrow between t_PA and t_direct
      const midY = PAD_TOP + plotH * 0.56;
      ctx.strokeStyle = deltaMs >= 0 ? "#00E676" : "#FF5252";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xPa, midY);
      ctx.lineTo(xAc, midY);
      ctx.stroke();
      ctx.setLineDash([]);

      const midX = (xPa + xAc) * 0.5;
      const labelText = `Δt = ${deltaMs >= 0 ? "+" : ""}${deltaMs.toFixed(
        1
      )} ms`;
      ctx.font = "bold 10.5px 'JetBrains Mono', 'SF Mono', monospace";
      const textW = ctx.measureText(labelText).width + 12;
      ctx.fillStyle = "#0F172A";
      ctx.fillRect(midX - textW / 2, midY - 10, textW, 19);
      ctx.strokeStyle = deltaMs >= 0 ? "#00E676" : "#FF5252";
      ctx.strokeRect(midX - textW / 2, midY - 10, textW, 19);
      ctx.fillStyle = deltaMs >= 0 ? "#00E676" : "#FF8A80";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(labelText, midX, midY - 0.5);
    }

    // Draw ETC Envelope Curve
    if (etcDb.length > 1 && etcTimeMs.length === etcDb.length) {
      const traceColor = isStep1 ? "#00E5FF" : "#FFB300";
      const fillGrad = ctx.createLinearGradient(0, PAD_TOP, 0, PAD_TOP + plotH);
      if (isStep1) {
        fillGrad.addColorStop(0, "rgba(0, 229, 255, 0.35)");
        fillGrad.addColorStop(1, "rgba(0, 229, 255, 0.02)");
      } else {
        fillGrad.addColorStop(0, "rgba(255, 179, 0, 0.35)");
        fillGrad.addColorStop(1, "rgba(255, 179, 0, 0.02)");
      }

      ctx.beginPath();
      ctx.moveTo(timeToX(etcTimeMs[0]), dbToY(-60));
      for (let i = 0; i < etcDb.length; i++) {
        ctx.lineTo(timeToX(etcTimeMs[i]), dbToY(etcDb[i]));
      }
      ctx.lineTo(timeToX(etcTimeMs[etcTimeMs.length - 1]), dbToY(-60));
      ctx.closePath();
      ctx.fillStyle = fillGrad;
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < etcDb.length; i++) {
        const x = timeToX(etcTimeMs[i]);
        const y = dbToY(etcDb[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = traceColor;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Draw PA Baseline Marker (t_PA) — strictly anchored at timeToX(tPaMs)
    if (tPaMs !== null) {
      const xPa = timeToX(tPaMs);
      ctx.strokeStyle = "#00E5FF";
      ctx.lineWidth = isStep1 ? 2.2 : 1.6;
      ctx.setLineDash(isStep1 ? [] : [5, 4]);
      ctx.beginPath();
      ctx.moveTo(xPa, PAD_TOP);
      ctx.lineTo(xPa, height - PAD_BOTTOM);
      ctx.stroke();
      ctx.setLineDash([]);

      const paText =
        paBleedDetectedMs !== null
          ? `t_PA ${tPaMs.toFixed(1)} ms (Notched)`
          : `t_PA = ${tPaMs.toFixed(1)} ms`;
      drawAnchoredPill(
        xPa,
        4,
        paText,
        "#00E5FF",
        "rgba(8, 47, 73, 0.90)",
        "#00E5FF"
      );
    }

    // Draw Rejected Pre-Echoes & Secondary Reflection Markers — strictly anchored at timeToX(refl.time_ms)
    if (!isStep1 && rejectedReflections.length > 0) {
      rejectedReflections.slice(0, 2).forEach((refl, idx) => {
        const xRefl = timeToX(refl.time_ms);
        ctx.strokeStyle = "#FF3B3B";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(xRefl, PAD_TOP);
        ctx.lineTo(xRefl, height - PAD_BOTTOM);
        ctx.stroke();
        ctx.setLineDash([]);

        const yPeak = dbToY(refl.level_db);
        ctx.fillStyle = "#FF3B3B";
        ctx.beginPath();
        ctx.arc(xRefl, yPeak, 3.2, 0, Math.PI * 2);
        ctx.fill();

        if (idx === 0) {
          const isPreEcho =
            tAcousticMs !== null && refl.time_ms < tAcousticMs - 1.5;
          const reflLabel = isPreEcho
            ? `Pre-Echo Rejected (${refl.time_ms.toFixed(1)} ms)`
            : `Reflection Rejected (${refl.time_ms.toFixed(1)} ms)`;
          drawAnchoredPill(
            xRefl,
            PAD_TOP + 26,
            reflLabel,
            "rgba(255, 59, 59, 0.75)",
            "rgba(69, 10, 10, 0.88)",
            "#FF8A80"
          );
        }
      });
    }

    // Draw Secondary Marker at P_max if it differs slightly from the Leading Edge (t_direct)
    if (
      !isStep1 &&
      globalMaxMs !== null &&
      tAcousticMs !== null &&
      Math.abs(globalMaxMs - tAcousticMs) >= 0.08
    ) {
      const xPmax = timeToX(globalMaxMs);
      ctx.strokeStyle = "#FFB300";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xPmax, PAD_TOP);
      ctx.lineTo(xPmax, height - PAD_BOTTOM);
      ctx.stroke();
      ctx.setLineDash([]);

      drawAnchoredPill(
        xPmax,
        PAD_TOP + 26,
        `P_max (${globalMaxMs.toFixed(1)} ms)`,
        "#FFB300",
        "rgba(69, 39, 6, 0.90)",
        "#FDE68A"
      );
    }

    // Draw Primary Direct Arrival Marker (t_direct) — strictly anchored at timeToX(tAcousticMs)
    if (!isStep1 && tAcousticMs !== null) {
      const xAc = timeToX(tAcousticMs);
      ctx.strokeStyle = "#00E676";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(xAc, PAD_TOP);
      ctx.lineTo(xAc, height - PAD_BOTTOM);
      ctx.stroke();

      drawAnchoredPill(
        xAc,
        PAD_TOP + 3,
        `Direct Arrival (Locked) • ${tAcousticMs.toFixed(1)} ms`,
        "#00E676",
        "rgba(5, 46, 22, 0.92)",
        "#00E676"
      );
    }

    // Draw interactive hover crosshair for Manual Peak Override
    if (hoverTimeMs !== null && onManualPeakSelect) {
      const xHover = timeToX(hoverTimeMs);
      ctx.strokeStyle = "rgba(248, 250, 252, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(xHover, PAD_TOP);
      ctx.lineTo(xHover, height - PAD_BOTTOM);
      ctx.stroke();
      ctx.setLineDash([]);

      drawAnchoredPill(
        xHover,
        height - PAD_BOTTOM - 22,
        `Click to snap peak @ ${hoverTimeMs.toFixed(1)} ms`,
        "#94A3B8",
        "rgba(15, 23, 42, 0.92)",
        "#F8FAFC"
      );
    }
  }, [
    etcDb,
    etcTimeMs,
    tPaMs,
    tAcousticMs,
    globalMaxMs,
    paBleedDetectedMs,
    rejectedReflections,
    hoverTimeMs,
    onManualPeakSelect,
    maxTimeMs,
    isStep1,
    height,
  ]);

  return (
    <div style={{ width: "100%", position: "relative" }}>
      <canvas
        ref={canvasRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onClick={handleClick}
        title={
          onManualPeakSelect
            ? "Click anywhere on the Impulse Response waveform to snap t_direct to the nearest local peak"
            : undefined
        }
        style={{
          width: "100%",
          height: `${height}px`,
          display: "block",
          borderRadius: "6px",
          border: "1px solid #1E293B",
          cursor: onManualPeakSelect ? "crosshair" : "default",
        }}
      />
    </div>
  );
};
