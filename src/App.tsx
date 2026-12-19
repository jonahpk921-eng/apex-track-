import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, MouseEvent as ReactMouseEvent } from "react";
// "import type" only brings in TypeScript names. The real MediaPipe code is still
// loaded lazily (only when tracking turns on), exactly like before.
import type { FaceDetector as FaceDetectorTask, ObjectDetector as ObjectDetectorTask } from "@mediapipe/tasks-vision";
import "./App.css";

type SubjectIconKind = "car" | "plane" | "person" | "animal" | "all";

type Detection = { bbox: number[]; class: string; score: number };
type Candidate = { bbox: number[]; className: string; score: number };
// A rectangle of the camera frame, in camera pixels.
type Region = { x: number; y: number; w: number; h: number };
type Fileset = Awaited<ReturnType<typeof import("@mediapipe/tasks-vision").FilesetResolver.forVisionTasks>>;

// The locked subject. Position (cx, cy) is the box centre; vx/vy is its speed in
// camera pixels per millisecond, so the box can be moved between AI results.
type Track = {
  cx: number; cy: number; w: number; h: number;
  vx: number; vy: number;
  t: number;          // time of the camera frame this state belongs to
  lastSeen: number;   // time of the last frame where the AI actually found it
  hits: number;       // how many times the AI has found it since locking
  misses: number;     // AI passes in a row without finding it
  className: string;  // lower case, e.g. "car"
  score: number;
  cropBoost: number;  // >1 when the subject touched the edge of the last zoomed crop
};

// Eye AF. Positions are stored RELATIVE to the person box (0 = left/top edge,
// 1 = right/bottom edge), so the eye box rides along with the fast person tracker.
type EyeState = {
  valid: boolean;
  relX: number; relY: number; relSize: number;
  faceRelX: number; faceRelY: number; faceRelW: number;
  useRight: boolean;
  misses: number;
};

type PendingTap = { x: number; y: number; t: number; attempts: number };

// requestVideoFrameCallback types, written here so the file compiles on any TypeScript version.
type FrameMetadata = { presentationTime?: number; expectedDisplayTime?: number; captureTime?: number };
type FrameCallbackVideo = {
  requestVideoFrameCallback?: (callback: (now: number, metadata: FrameMetadata) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

// ---- AI settings -----------------------------------------------------------
// Main subject detector (MediaPipe EfficientDet-Lite0). For more accuracy at the
// cost of speed, try "efficientdet_lite2/float32" in this URL.
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
// Face detector used for eye autofocus on people.
const FACE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
// The eye box is only used when the face detector is at least this sure (0 to 1).
const EYE_CONFIDENCE = 0.6;
// Run the eye step every N detection passes. Raise to 2 if the phone feels slow.
const EYE_EVERY_N = 1;

// ---- Speed settings --------------------------------------------------------
// Run the AI once per new camera frame (Safari 15.4+). false = old timer loop.
const USE_VIDEO_FRAME_CALLBACK = true;
// Timer loop only: how often to check for a new frame (old value was 16).
const FALLBACK_POLL_MS = 8;
// Upper limit on AI passes per second. Higher = snappier but hotter phone.
const MAX_DETECT_FPS = 30;
// Camera frame rate to ask for. 60 shortens the camera's own delay; use 30 if the phone gets hot.
const CAMERA_IDEAL_FPS = 60;
// After a lock, look at a zoomed square around the subject instead of the whole frame.
const USE_CROP_TRACKING = true;
// The detector works on 320 x 320 pictures internally, so crops are drawn at that size.
const CROP_INPUT_SIZE = 320;
// Crop size compared with the subject's box (2.2 = a bit more than twice as wide).
const CROP_PADDING = 2.2;
// Smallest crop, as a share of the frame's short side. Stops crops getting too tight.
const CROP_MIN_FRACTION = 0.2;
// While locked, every Nth pass still scans the whole frame for other subjects.
const FULL_SCAN_EVERY_N = 5;
// Experiment: shrink the whole frame before the full scan. Measure with the readout.
const DOWNSCALE_FULL_FRAME = false;
const FULL_FRAME_LONG_SIDE = 640;
// When a tap misses every outline, search a zoomed square this big around the tap.
const TAP_SEARCH_FRACTION = 0.45;
// Give up the tap search after this long.
const TAP_SEARCH_MS = 600;

// ---- Tracking feel -------------------------------------------------------
// How much each new AI result corrects the box (1 = jump straight to it).
const POSITION_SMOOTHING = 0.85;
// How quickly the speed estimate reacts (lower = steadier, higher = reacts faster).
const VELOCITY_SMOOTHING = 0.35;
// Box size changes are noisier, so they are smoothed more.
const SIZE_SMOOTHING = 0.5;
// Eye box smoothing (the old value was 0.6).
const EYE_SMOOTHING = 0.6;
// Never move the box ahead by more than this (protects against overshooting).
const MAX_PREDICT_MS = 120;
// Keep showing the moving box this long after the AI last saw the subject.
const COAST_MS = 200;
// Release the lock and search again after the subject has been missing this long.
const LOST_UNLOCK_MS = 1500;
// Once locked, keep following the subject down to this share of the slider value
// (motion blur lowers the AI's confidence; this stops the lock dropping out).
const LOCKED_CONFIDENCE_FACTOR = 0.7;
// How far (in box diagonals) a new detection may be from where we expected it.
const MATCH_MAX_DISTANCE = 1.2;
const MATCH_MAX_DISTANCE_LOST = 4;
// Dashed candidate outlines older than this are not drawn.
const CANDIDATE_MAX_AGE_MS = 500;
// Eye AF: crop around the predicted face, this many face-widths across.
const FACE_CROP_PADDING = 2.4;
const FACE_CROP_MIN_PX = 48;
const FACE_INPUT_MAX = 384;
// Only switch which eye is used when the other one is clearly closer to the camera.
const EYE_SWITCH_RATIO = 1.25;
// Show the eye box while the eye was found within this many passes.
const EYE_MISSES_ALLOWED = 3;
// On-screen speed readout.
const SHOW_PERF_HUD = true;
const PERF_UPDATE_MS = 500;

// What each subject mode looks for (COCO class names used by EfficientDet).
const SUBJECT_GROUPS: Record<string, string[]> = {
  Cars: ["car", "truck", "bus", "motorcycle", "bicycle", "train", "boat"],
  Planes: ["airplane"],
  People: ["person"],
  Animals: ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
  "All subjects": [
    "car", "truck", "bus", "motorcycle", "bicycle", "train", "boat",
    "airplane", "person", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe",
  ],
};
// ---------------------------------------------------------------------------

// Mobile layout and full-screen preview styles. Kept here so this file is all you need to update.
const APP_CSS = `
html, body { max-width: 100%; overflow-x: hidden; -webkit-text-size-adjust: 100%; }
.app button, .app label { -webkit-tap-highlight-color: transparent; }
.video-stage { position: relative; }

/* Full-screen button, floating on the preview */
.fs-toggle {
  position: absolute; top: 10px; right: 10px; z-index: 30;
  min-height: 40px; padding: 0 14px; border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.35);
  background: rgba(0,0,0,0.6); color: #fff;
  font: inherit; font-size: 12px; font-weight: 700; letter-spacing: 0.08em;
  cursor: pointer;
  -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px);
}

/* Full-screen preview: fills the screen, boxes stay on top of the picture */
.video-stage.is-fullscreen {
  position: fixed !important; inset: 0 !important;
  width: 100vw !important; height: 100vh !important; height: 100dvh !important;
  max-width: none !important; max-height: none !important;
  margin: 0 !important; padding: 0 !important; border: 0 !important;
  border-radius: 0 !important; aspect-ratio: auto !important;
  background: #000 !important; z-index: 9999 !important;
  display: flex !important; align-items: center; justify-content: center;
  overflow: hidden !important;
}
.video-stage.is-fullscreen video {
  width: 100% !important; height: 100% !important;
  max-width: none !important; max-height: none !important;
  aspect-ratio: auto !important; border-radius: 0 !important;
  object-fit: contain !important;
}
.video-stage.is-fullscreen .video-footer,
.video-stage.is-fullscreen > .hint { display: none !important; }
.video-stage.is-fullscreen .fs-toggle {
  position: fixed;
  top: calc(env(safe-area-inset-top, 0px) + 10px);
  right: calc(env(safe-area-inset-right, 0px) + 10px);
}
.fs-hud {
  position: fixed; z-index: 30;
  top: calc(env(safe-area-inset-top, 0px) + 10px);
  left: calc(env(safe-area-inset-left, 0px) + 10px);
  max-width: calc(100% - 170px);
  display: flex; align-items: center; gap: 8px;
}
.fs-status {
  min-width: 0; padding: 10px 12px; border-radius: 10px;
  background: rgba(0,0,0,0.6); color: #fff; font-size: 12px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.fs-track {
  flex: none; min-height: 40px; padding: 0 12px; border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.35);
  background: rgba(0,0,0,0.6); color: #fff;
  font: inherit; font-size: 12px; font-weight: 700; letter-spacing: 0.06em;
  cursor: pointer;
}

/* Speed readout (detection fps, AI time, delay). Taps pass straight through it. */
.perf-hud {
  position: absolute; z-index: 25; top: 10px; left: 10px;
  pointer-events: none; white-space: pre;
  padding: 6px 8px; border-radius: 8px;
  background: rgba(0,0,0,0.6); color: #fff;
  font: 600 10px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
}
.video-stage.is-fullscreen .perf-hud {
  position: fixed; top: auto;
  bottom: calc(env(safe-area-inset-bottom, 0px) + 10px);
  left: calc(env(safe-area-inset-left, 0px) + 10px);
}

/* Phones and small tablets: one column, bigger touch targets */
@media (max-width: 860px) {
  .workspace { display: flex !important; flex-direction: column !important; gap: 16px !important; }
  .video-panel, .controls { width: 100% !important; max-width: 100% !important; min-width: 0 !important; box-sizing: border-box; }
  .topbar { flex-wrap: wrap; gap: 8px; }
  .hero h2 { font-size: clamp(30px, 10vw, 52px) !important; line-height: 1.05 !important; }
  .app button, .upload-button, .toggle, .primary-button, .mode { min-height: 44px; }
}
`;

// ---- Small helpers -----------------------------------------------------------

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

// Smooth a measurement for the readout (keeps 80% of the old value).
const ema = (previous: number, value: number) => (previous ? previous * 0.8 + value * 0.2 : value);

function emptyEye(): EyeState {
  return { valid: false, relX: 0, relY: 0, relSize: 0, faceRelX: 0, faceRelY: 0, faceRelW: 0, useRight: true, misses: 99 };
}

// Where the box should be at time t: last position plus speed x elapsed time (capped).
function predictBox(track: Track, t: number): number[] {
  const dt = clamp(t - track.t, 0, MAX_PREDICT_MS);
  const cx = track.cx + track.vx * dt;
  const cy = track.cy + track.vy * dt;
  return [cx - track.w / 2, cy - track.h / 2, track.w, track.h];
}

function newTrack(detection: Detection, t: number): Track {
  const [x, y, w, h] = detection.bbox;
  return {
    cx: x + w / 2, cy: y + h / 2, w, h, vx: 0, vy: 0,
    t, lastSeen: t, hits: 1, misses: 0,
    className: detection.class, score: detection.score, cropBoost: 1,
  };
}

// The "alpha-beta" tracker: correct position, speed and size from a new AI result.
function updateTrack(track: Track, detection: Detection, t: number) {
  const [x, y, w, h] = detection.bbox;
  const mx = x + w / 2;
  const my = y + h / 2;
  const dt = Math.max(1, t - track.t);

  if (t - track.lastSeen > COAST_MS) {
    // Found again after a longer gap: start fresh instead of trusting an old speed.
    track.cx = mx; track.cy = my; track.vx = 0; track.vy = 0; track.hits = 0;
  } else if (track.hits === 1) {
    // Second sighting: speed comes straight from the last two positions.
    track.vx = (mx - track.cx) / dt;
    track.vy = (my - track.cy) / dt;
    track.cx = mx; track.cy = my;
  } else {
    const pdt = Math.min(dt, MAX_PREDICT_MS);
    const px = track.cx + track.vx * pdt;
    const py = track.cy + track.vy * pdt;
    const rx = mx - px; // how far off the prediction was
    const ry = my - py;
    track.cx = px + POSITION_SMOOTHING * rx;
    track.cy = py + POSITION_SMOOTHING * ry;
    track.vx += (VELOCITY_SMOOTHING * rx) / dt;
    track.vy += (VELOCITY_SMOOTHING * ry) / dt;
  }

  // Sanity limit on speed so one bad detection cannot fling the box away.
  const maxSpeed = Math.hypot(track.w, track.h) / 40;
  const speed = Math.hypot(track.vx, track.vy);
  if (speed > maxSpeed) {
    track.vx *= maxSpeed / speed;
    track.vy *= maxSpeed / speed;
  }

  track.w += SIZE_SMOOTHING * (w - track.w);
  track.h += SIZE_SMOOTHING * (h - track.h);
  track.t = t;
  track.lastSeen = t;
  track.hits += 1;
  track.misses = 0;
  track.score = detection.score;
}

function overlapRatio(a: number[], b: number[]): number {
  const iw = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const inter = iw * ih;
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

// Same matching rules as before (distance, overlap, plausible size); lower is better.
function matchCost(predicted: number[], box: number[], score: number, maxDistance: number, misses: number): number {
  const [px, py, pw, ph] = predicted;
  const [x, y, w, h] = box;
  const diagonal = Math.max(1, Math.hypot(pw, ph));
  const relativeDistance = Math.hypot(x + w / 2 - (px + pw / 2), y + h / 2 - (py + ph / 2)) / diagonal;
  const overlap = overlapRatio(predicted, box);
  const minSizeRatio = Math.max(0.3, 0.55 - misses * 0.01);
  const maxSizeRatio = Math.min(3.5, 1.8 + misses * 0.04);
  const widthRatio = w / Math.max(1, pw);
  const heightRatio = h / Math.max(1, ph);
  if (widthRatio < minSizeRatio || widthRatio > maxSizeRatio || heightRatio < minSizeRatio || heightRatio > maxSizeRatio) {
    return Infinity;
  }
  if (relativeDistance > maxDistance && overlap < 0.03) return Infinity;
  return relativeDistance - overlap * 1.2 - score * 0.02;
}

// A square of the frame centred on (cx, cy), pushed back inside the picture if needed.
function squareRegion(cx: number, cy: number, side: number, frameW: number, frameH: number): Region {
  const s = Math.max(1, Math.min(side, frameW, frameH));
  return { x: clamp(cx - s / 2, 0, frameW - s), y: clamp(cy - s / 2, 0, frameH - s), w: s, h: s };
}

// True when a box touches a crop edge that is not also the edge of the picture.
function touchesCropEdge(box: number[], region: Region, frameW: number, frameH: number): boolean {
  const m = 2;
  return (
    (box[0] <= region.x + m && region.x > 0) ||
    (box[1] <= region.y + m && region.y > 0) ||
    (box[0] + box[2] >= region.x + region.w - m && region.x + region.w < frameW) ||
    (box[1] + box[3] >= region.y + region.h - m && region.y + region.h < frameH)
  );
}

// Tap picking: smallest box that contains the tap, otherwise the nearest box close by.
function pickAt<T extends { bbox: number[] }>(list: T[], x: number, y: number): T | null {
  let chosen: T | null = null;
  let smallestArea = Infinity;
  for (const item of list) {
    const [bx, by, bw, bh] = item.bbox;
    if (x >= bx && x <= bx + bw && y >= by && y <= by + bh && bw * bh < smallestArea) {
      smallestArea = bw * bh;
      chosen = item;
    }
  }
  if (chosen) return chosen;
  let bestDistance = Infinity;
  for (const item of list) {
    const [bx, by, bw, bh] = item.bbox;
    const distance = Math.hypot(x - (bx + bw / 2), y - (by + bh / 2));
    const tolerance = Math.max(45, Math.hypot(bw, bh) * 0.35);
    if (distance <= tolerance && distance < bestDistance) {
      bestDistance = distance;
      chosen = item;
    }
  }
  return chosen;
}

function SubjectIcon({ kind }: { kind: SubjectIconKind }) {
  const common = {
    width: 25,
    height: 25,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    focusable: "false" as const,
  };

  switch (kind) {
    case "car":
      return <svg {...common}><path d="M4 14.5 5.8 9.8a2 2 0 0 1 1.9-1.3h8.6a2 2 0 0 1 1.9 1.3l1.8 4.7v4H4z" /><path d="M6 14.5h12M7 8.5l1-3h8l1 3M4 12H2.8M21.2 12H20M7 18.5v1.2M17 18.5v1.2" /><circle cx="7.5" cy="15.5" r=".8" /><circle cx="16.5" cy="15.5" r=".8" /></svg>;
    case "plane":
      return <svg {...common}><path d="M21.5 3.5 14 21l-3.5-7.5L3 10z" /><path d="m10.5 13.5 4-4" /></svg>;
    case "person":
      return <svg {...common}><circle cx="12" cy="6.5" r="3" /><path d="M6.5 21v-2.5a5.5 5.5 0 0 1 11 0V21M9 13.5l3 2 3-2" /></svg>;
    case "animal":
      return <svg {...common}><path d="M7.2 9.5 5 5.8 9 6.5 12 5l3 1.5 4-.7-2.2 3.7v5.2a4.8 4.8 0 0 1-9.6 0z" /><path d="M9.5 12h.1M14.5 12h.1M10 15.5q2 1.5 4 0M7.2 9.5 4 8M16.8 9.5 20 8" /></svg>;
    case "all":
      return <svg {...common}><circle cx="12" cy="12" r="8.5" /><circle cx="12" cy="12" r="3" /><path d="M12 1.5v4M12 18.5v4M1.5 12h4M18.5 12h4" /></svg>;
  }
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const liveStreamRef = useRef<MediaStream | null>(null);

  // The locked subject (position + speed), the eye, and a pending "search where I tapped".
  const trackRef = useRef<Track | null>(null);
  const eyeRef = useRef<EyeState>(emptyEye());
  const pendingTapRef = useRef<PendingTap | null>(null);
  // Latest eligible detections from a full-frame scan let the user tap a visible candidate.
  const candidateBoxesRef = useRef<Candidate[]>([]);
  const candidatesTimeRef = useRef(0);
  const confidenceRef = useRef(60);
  const boxColorRef = useRef("#00FF66");
  const subjectTypeRef = useRef("Cars");
  const statusRef = useRef("");
  // Numbers for the on-screen speed readout.
  const perfRef = useRef({
    windowStart: 0, passes: 0, crops: 0, draws: 0,
    aiMs: 0, eyeMs: 0, lagMs: 0, lagFromCamera: false,
    loop: "-", delegate: "-", afX: -1, afY: -1,
  });
  const perfTextRef = useRef<HTMLDivElement>(null);

  const [videoURL, setVideoURL] = useState("");
  const [liveCameraActive, setLiveCameraActive] = useState(false);
  const [tracking, setTracking] = useState(false);
  const [confidence, setConfidence] = useState(60);
  const [boxHue, setBoxHue] = useState(145);
  const boxColor = `hsl(${boxHue}, 100%, 50%)`;
  const [subjectType, setSubjectType] = useState("Cars");
  const [aiStatus, setAiStatus] = useState("AI not started");
  const [fullscreen, setFullscreen] = useState(false);

  // Only update the status text when it actually changes (avoids re-drawing the page every frame).
  function showStatus(message: string) {
    if (statusRef.current === message) return;
    statusRef.current = message;
    setAiStatus(message);
  }

  function clearTarget() {
    trackRef.current = null;
    eyeRef.current = emptyEye();
  }

  // Keep the latest slider value available without restarting/reloading the AI model.
  useEffect(() => {
    confidenceRef.current = confidence;
  }, [confidence]);

  // Keep the chosen overlay color available to the animation loop.
  useEffect(() => {
    boxColorRef.current = boxColor;
  }, [boxColor]);

  // Attach the iPhone/browser camera stream to the preview video element.
  useEffect(() => {
    const video = videoRef.current;
    if (!liveCameraActive || !video || !liveStreamRef.current) return;
    video.srcObject = liveStreamRef.current;
    void video.play().catch((error) => {
      console.warn("Live camera preview could not start:", error);
    });
  }, [liveCameraActive]);

  // Subject category changes what the AI looks for, while motion tracking stays active.
  useEffect(() => {
    subjectTypeRef.current = subjectType;
  }, [subjectType]);

  useEffect(() => {
    clearTarget();
    pendingTapRef.current = null;
    candidateBoxesRef.current = [];
    candidatesTimeRef.current = 0;
  }, [videoURL, tracking, subjectType]);

  // ---- AI detection ----------------------------------------------------------
  // Runs once per new camera frame (requestVideoFrameCallback), or on a short timer
  // on browsers without it. After a lock, most passes look at a zoomed crop around
  // the subject; every FULL_SCAN_EVERY_N passes it scans the whole frame.
  useEffect(() => {
    if (!tracking || (!videoURL && !liveCameraActive)) return;

    let active = true;
    // Detectors are loaded only while tracking is on, to keep iPhone memory use down.
    let model: ObjectDetectorTask | null = null;
    let faceDetector: FaceDetectorTask | null = null;
    let fileset: Fileset | null = null;
    let modelDelegate: "GPU" | "CPU" = "GPU";
    let faceLoading = false;
    let switchingToCpu = false;
    let lastTimestamp = 0;
    let lastVideoTime = -1;
    let lastRunAt = 0;
    let passCount = 0;
    let eyeTick = 0;
    let errorStreak = 0;
    let frameW = 0;
    let frameH = 0;
    let frameHandle = 0;
    let timerId = 0;

    const cropCanvas = document.createElement("canvas");
    cropCanvas.width = CROP_INPUT_SIZE;
    cropCanvas.height = CROP_INPUT_SIZE;
    const cropCtx = cropCanvas.getContext("2d");
    const fullCanvas = document.createElement("canvas");
    const fullCtx = fullCanvas.getContext("2d");
    const faceCanvas = document.createElement("canvas");
    const faceCtx = faceCanvas.getContext("2d");

    // The element we register frame callbacks on (cancelled on the same element later).
    const frameVideo = videoRef.current as unknown as FrameCallbackVideo | null;
    const canUseFrameCallback =
      USE_VIDEO_FRAME_CALLBACK && !!frameVideo && typeof frameVideo.requestVideoFrameCallback === "function";
    const minGapMs = 1000 / MAX_DETECT_FPS;

    // MediaPipe VIDEO mode needs every timestamp to be later than the one before.
    const nextTimestamp = () => {
      lastTimestamp = Math.max(performance.now(), lastTimestamp + 1);
      return lastTimestamp;
    };

    async function loadSubjectDetector(preferred: "GPU" | "CPU") {
      const { FilesetResolver, ObjectDetector } = await import("@mediapipe/tasks-vision");
      if (!fileset) fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      const makeOptions = (delegate: "GPU" | "CPU") => ({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO" as const,
        scoreThreshold: 0.1,
        maxResults: 15,
      });
      let detector: ObjectDetectorTask;
      let used = preferred;
      try {
        detector = await ObjectDetector.createFromOptions(fileset, makeOptions(preferred));
      } catch (error) {
        if (preferred === "CPU") throw error;
        used = "CPU";
        detector = await ObjectDetector.createFromOptions(fileset, makeOptions("CPU"));
      }
      // Warm-up: the very first GPU run compiles shaders and is slow. Do it now,
      // on a blank picture, so the first real lock-on isn't delayed.
      try {
        const warm = document.createElement("canvas");
        warm.width = 64;
        warm.height = 64;
        warm.getContext("2d")?.fillRect(0, 0, 64, 64);
        detector.detectForVideo(warm, nextTimestamp());
      } catch {
        // Warm-up is optional.
      }
      return { detector, used };
    }

    async function loadFaceDetector() {
      if (faceLoading || faceDetector || !fileset) return;
      faceLoading = true;
      try {
        const { FaceDetector } = await import("@mediapipe/tasks-vision");
        const faceOptions = (delegate: "GPU" | "CPU") => ({
          baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate },
          runningMode: "IMAGE" as const,
          minDetectionConfidence: 0.5,
        });
        let detector: FaceDetectorTask;
        try {
          detector = await FaceDetector.createFromOptions(fileset, faceOptions("GPU"));
        } catch {
          detector = await FaceDetector.createFromOptions(fileset, faceOptions("CPU"));
        }
        if (!active) {
          try { detector.close(); } catch { /* already closed */ }
          return;
        }
        try {
          const warm = document.createElement("canvas");
          warm.width = 64;
          warm.height = 64;
          warm.getContext("2d")?.fillRect(0, 0, 64, 64);
          detector.detect(warm);
        } catch {
          // Warm-up is optional.
        }
        faceDetector = detector;
      } catch (faceError) {
        console.warn("Eye detection could not load; using the person box:", faceError);
      } finally {
        faceLoading = false;
      }
    }

    // If the GPU keeps failing (for example after iOS reclaims memory), carry on with the CPU.
    async function switchToCpu() {
      if (switchingToCpu) return;
      switchingToCpu = true;
      const old = model;
      model = null;
      try { old?.close(); } catch { /* already closed */ }
      try {
        const { detector } = await loadSubjectDetector("CPU");
        if (!active) {
          detector.close();
          return;
        }
        model = detector;
        modelDelegate = "CPU";
        perfRef.current.delegate = "CPU";
        errorStreak = 0;
      } catch (error) {
        showStatus(`AI error: ${error instanceof Error ? error.message : String(error)}`);
      } finally {
        switchingToCpu = false;
      }
    }

    // Look for a face in one region of the frame. Returns eye/nose points in camera pixels.
    function detectFace(video: HTMLVideoElement, region: Region) {
      if (!faceDetector || !faceCtx) return null;
      const scale = Math.min(1, FACE_INPUT_MAX / Math.max(region.w, region.h));
      const w = Math.max(1, Math.round(region.w * scale));
      const h = Math.max(1, Math.round(region.h * scale));
      if (faceCanvas.width !== w || faceCanvas.height !== h) {
        faceCanvas.width = w;
        faceCanvas.height = h;
      }
      faceCtx.drawImage(video, region.x, region.y, region.w, region.h, 0, 0, w, h);
      const result = faceDetector.detect(faceCanvas);

      let best: (typeof result.detections)[number] | null = null;
      let bestScore = 0;
      for (const d of result.detections ?? []) {
        const score = d.categories?.[0]?.score ?? 0;
        if (score < EYE_CONFIDENCE || (d.keypoints?.length ?? 0) < 3) continue;
        if (score > bestScore) {
          bestScore = score;
          best = d;
        }
      }
      if (!best) return null;

      const toVideo = (k: { x: number; y: number }): [number, number] => [region.x + k.x * region.w, region.y + k.y * region.h];
      const right = toVideo(best.keypoints[0]); // person's right eye
      const left = toVideo(best.keypoints[1]); // person's left eye
      const nose = toVideo(best.keypoints[2]); // nose tip
      const box = best.boundingBox;
      const faceW = box ? box.width / scale : Math.hypot(right[0] - left[0], right[1] - left[1]) * 2.5;
      const faceCx = box ? region.x + (box.originX + box.width / 2) / scale : (right[0] + left[0]) / 2;
      const faceCy = box ? region.y + (box.originY + box.height / 2) / scale : nose[1];
      return { right, left, nose, faceCx, faceCy, faceW };
    }

    // Eye AF: first search a small crop around where the face should be now; if that
    // fails, search the top half of the person box (the old method).
    function runEye(video: HTMLVideoElement, track: Track): boolean {
      const [bx, by, bw, bh] = predictBox(track, track.t);
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const eye = eyeRef.current;
      const attempts: Region[] = [];

      if (eye.valid && eye.misses < EYE_MISSES_ALLOWED) {
        const side = Math.max(eye.faceRelW * bw * FACE_CROP_PADDING, FACE_CROP_MIN_PX);
        attempts.push(squareRegion(bx + eye.faceRelX * bw, by + eye.faceRelY * bh, side, vw, vh));
      }
      const cx = Math.max(0, bx);
      const cy = Math.max(0, by);
      const cw = Math.min(vw - cx, bw);
      const ch = Math.min(vh - cy, bh * 0.5);
      if (cw > 24 && ch > 24) attempts.push({ x: cx, y: cy, w: cw, h: ch });

      for (const region of attempts) {
        const face = detectFace(video, region);
        if (!face) continue;

        const { right, left, nose } = face;
        const distRight = Math.hypot(right[0] - nose[0], right[1] - nose[1]);
        const distLeft = Math.hypot(left[0] - nose[0], left[1] - nose[1]);
        // The eye farther from the nose is the one closer to the camera. Only switch
        // eyes when the other one is clearly closer, so the box doesn't flicker.
        let useRight = distRight >= distLeft;
        if (eye.valid && eye.misses < EYE_MISSES_ALLOWED) {
          useRight = eye.useRight ? !(distLeft > distRight * EYE_SWITCH_RATIO) : distRight > distLeft * EYE_SWITCH_RATIO;
        }
        const [ex, ey] = useRight ? right : left;
        const size = Math.max(14, Math.hypot(right[0] - left[0], right[1] - left[1]) * 0.5);

        const fresh = !eye.valid || eye.misses >= EYE_MISSES_ALLOWED || eye.useRight !== useRight;
        const blend = (old: number, value: number) => (fresh ? value : old + (value - old) * EYE_SMOOTHING);
        eye.relX = blend(eye.relX, (ex - bx) / bw);
        eye.relY = blend(eye.relY, (ey - by) / bh);
        eye.relSize = blend(eye.relSize, size / bw);
        eye.faceRelX = blend(eye.faceRelX, (face.faceCx - bx) / bw);
        eye.faceRelY = blend(eye.faceRelY, (face.faceCy - by) / bh);
        eye.faceRelW = blend(eye.faceRelW, face.faceW / bw);
        eye.useRight = useRight;
        eye.valid = true;
        eye.misses = 0;
        return true;
      }
      return false;
    }

    // One AI pass on the newest camera frame.
    function processFrame(frameTime: number, arrivalTime: number, fromCamera: boolean) {
      const video = videoRef.current;
      if (!model || !video || video.readyState < 2 || video.videoWidth === 0) return;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw !== frameW || vh !== frameH) {
        // The phone rotated (or a new clip loaded): old coordinates no longer apply.
        if (frameW !== 0) {
          clearTarget();
          candidateBoxesRef.current = [];
        }
        frameW = vw;
        frameH = vh;
      }
      const shortSide = Math.min(vw, vh);
      const passStart = performance.now();
      passCount += 1;
      let status: string | null = null;

      let pending = pendingTapRef.current;
      if (pending && frameTime - pending.t > TAP_SEARCH_MS) {
        pendingTapRef.current = null;
        pending = null;
        status = "No detected subject there — tap a visible outlined subject";
      }

      // 1. Decide where to look: a zoomed crop, or the whole frame.
      const track = trackRef.current;
      let region: Region | null = null;
      if (pending) {
        if (pending.attempts === 0) region = squareRegion(pending.x, pending.y, shortSide * TAP_SEARCH_FRACTION, vw, vh);
      } else if (USE_CROP_TRACKING && track && track.misses < 2 && passCount % FULL_SCAN_EVERY_N !== 0) {
        const [px, py, pw, ph] = predictBox(track, frameTime);
        const side = Math.max(
          Math.max(pw, ph) * CROP_PADDING * (1 + track.misses * 0.6) * track.cropBoost,
          shortSide * CROP_MIN_FRACTION,
        );
        if (side < shortSide * 0.9) region = squareRegion(px + pw / 2, py + ph / 2, side, vw, vh);
      }

      // 2. Prepare the picture for the AI.
      let source: HTMLVideoElement | HTMLCanvasElement = video;
      let offsetX = 0;
      let offsetY = 0;
      let scale = 1;
      if (region && cropCtx) {
        cropCtx.drawImage(video, region.x, region.y, region.w, region.h, 0, 0, CROP_INPUT_SIZE, CROP_INPUT_SIZE);
        source = cropCanvas;
        offsetX = region.x;
        offsetY = region.y;
        scale = region.w / CROP_INPUT_SIZE;
      } else {
        region = null;
        if (DOWNSCALE_FULL_FRAME && fullCtx && Math.max(vw, vh) > FULL_FRAME_LONG_SIDE) {
          const s = FULL_FRAME_LONG_SIDE / Math.max(vw, vh);
          const w = Math.round(vw * s);
          const h = Math.round(vh * s);
          if (fullCanvas.width !== w || fullCanvas.height !== h) {
            fullCanvas.width = w;
            fullCanvas.height = h;
          }
          fullCtx.drawImage(video, 0, 0, w, h);
          source = fullCanvas;
          scale = vw / w;
        }
      }

      // 3. Run the subject detector and convert boxes back to camera pixels.
      const result = model.detectForVideo(source, nextTimestamp());
      const aiMs = performance.now() - passStart;

      const predictions: Detection[] = [];
      for (const d of result.detections ?? []) {
        const box = d.boundingBox;
        const category = d.categories?.[0];
        if (!box || !category) continue;
        predictions.push({
          bbox: [offsetX + box.originX * scale, offsetY + box.originY * scale, box.width * scale, box.height * scale],
          class: String(category.categoryName ?? ""),
          score: Number(category.score ?? 0),
        });
      }

      const allowedClasses = SUBJECT_GROUPS[subjectTypeRef.current] ?? SUBJECT_GROUPS.Cars;
      const minScore = confidenceRef.current / 100;
      const eligible = predictions.filter((p) => allowedClasses.includes(p.class));
      const confident = eligible.filter((p) => p.score >= minScore);
      if (!region) {
        candidateBoxesRef.current = confident.map((p) => ({ bbox: [...p.bbox], className: p.class.toUpperCase(), score: p.score }));
        candidatesTimeRef.current = frameTime;
      }

      // 4. Update the target.
      if (pending) {
        const hit = pickAt(confident, pending.x, pending.y);
        if (hit) {
          trackRef.current = newTrack(hit, frameTime);
          eyeRef.current = emptyEye();
          pendingTapRef.current = null;
          status = `Tap-selected: ${hit.class.toUpperCase()} — tracking locked`;
        } else {
          pending.attempts += 1;
          if (pending.attempts >= 2) {
            pendingTapRef.current = null;
            status = "No detected subject there — tap a visible outlined subject";
          }
        }
      } else if (!track) {
        // Before a lock, pick the most confident eligible subject (same as before).
        const best = confident.reduce<Detection | null>((b, c) => (b === null || c.score > b.score ? c : b), null);
        if (best) {
          trackRef.current = newTrack(best, frameTime);
          eyeRef.current = emptyEye();
          status = "Target locked";
        } else {
          status = "AI running — searching for target";
        }
      } else {
        const lostFor = frameTime - track.lastSeen;
        const predicted = predictBox(track, frameTime);
        const recentlySeen = lostFor <= COAST_MS;
        const scoreFloor = recentlySeen ? minScore * LOCKED_CONFIDENCE_FACTOR : minScore;
        const maxDistance = recentlySeen ? MATCH_MAX_DISTANCE : MATCH_MAX_DISTANCE_LOST;
        let best: Detection | null = null;
        let bestCost = Infinity;
        for (const candidate of eligible) {
          // Keep following the same category in every subject mode.
          if (candidate.class !== track.className || candidate.score < scoreFloor) continue;
          const cost = matchCost(predicted, candidate.bbox, candidate.score, maxDistance, track.misses);
          if (cost < bestCost) {
            bestCost = cost;
            best = candidate;
          }
        }
        if (best) {
          updateTrack(track, best, frameTime);
          track.cropBoost = region && touchesCropEdge(best.bbox, region, vw, vh) ? 1.5 : 1;
          status = "Target locked";
        } else {
          track.misses += 1;
          if (lostFor > LOST_UNLOCK_MS) {
            clearTarget();
            status = "Target lost — automatically searching again";
          } else if (track.misses === 1) {
            status = "Target temporarily lost — searching nearby";
          }
        }
      }

      // 5. Eye autofocus for people.
      let eyeMs = 0;
      const current = trackRef.current;
      if (!current || current.className !== "person") {
        if (eyeRef.current.valid) eyeRef.current = emptyEye();
      } else if (current.misses === 0 && eyeTick++ % EYE_EVERY_N === 0) {
        if (!faceDetector) {
          void loadFaceDetector();
        } else {
          const eyeStart = performance.now();
          let found = false;
          try {
            found = runEye(video, current);
          } catch (faceError) {
            console.warn("Eye detection issue; using the person box:", faceError);
          }
          eyeMs = performance.now() - eyeStart;
          if (!found) eyeRef.current.misses += 1;
          status = eyeRef.current.misses < EYE_MISSES_ALLOWED ? "Eye AF locked" : "Person box (eye not confident)";
        }
      }

      if (status) showStatus(status);

      // 6. Numbers for the speed readout.
      const perf = perfRef.current;
      perf.passes += 1;
      if (region) perf.crops += 1;
      perf.aiMs = ema(perf.aiMs, aiMs);
      if (eyeMs) perf.eyeMs = ema(perf.eyeMs, eyeMs);
      perf.lagMs = ema(perf.lagMs, performance.now() - arrivalTime);
      perf.lagFromCamera = fromCamera;
    }

    function runPass(frameTime: number, arrivalTime: number, fromCamera: boolean) {
      try {
        processFrame(frameTime, arrivalTime, fromCamera);
        errorStreak = 0;
      } catch (detectionError) {
        // A single transient inference error should not kill the whole tracking loop.
        console.warn("Temporary AI detection issue; continuing:", detectionError);
        showStatus("AI recovering — retrying detection");
        errorStreak += 1;
        if (errorStreak >= 5 && modelDelegate === "GPU") void switchToCpu();
      }
    }

    // New camera frame is ready: run the AI right away (unless we're over the fps limit).
    const onVideoFrame = (now: number, metadata: FrameMetadata) => {
      if (!active) return;
      if (model && now - lastRunAt >= minGapMs - 4) {
        lastRunAt = now;
        const arrival = metadata.captureTime ?? metadata.presentationTime ?? now;
        runPass(metadata.expectedDisplayTime ?? now, arrival, metadata.captureTime !== undefined);
      }
      if (active && frameVideo?.requestVideoFrameCallback) {
        frameHandle = frameVideo.requestVideoFrameCallback(onVideoFrame);
      }
    };

    // Fallback for browsers without requestVideoFrameCallback: check for a new frame often.
    const poll = () => {
      if (!active) return;
      const video = videoRef.current;
      const now = performance.now();
      if (model && video && now - lastRunAt >= minGapMs - 4) {
        const newFrame = video.currentTime !== lastVideoTime;
        if (newFrame || (liveCameraActive && now - lastRunAt > 50)) {
          lastVideoTime = video.currentTime;
          lastRunAt = now;
          runPass(now, now, false);
        }
      }
      timerId = window.setTimeout(poll, FALLBACK_POLL_MS);
    };

    async function start() {
      try {
        showStatus("Loading subject detector...");
        const { detector, used } = await loadSubjectDetector("GPU");
        if (!active) {
          try { detector.close(); } catch { /* already closed */ }
          return;
        }
        model = detector;
        modelDelegate = used;
        perfRef.current.delegate = used;
        perfRef.current.loop = canUseFrameCallback ? "frame-callback" : "timer";
        showStatus("AI loaded — scanning video");
        if (canUseFrameCallback && frameVideo?.requestVideoFrameCallback) {
          frameHandle = frameVideo.requestVideoFrameCallback(onVideoFrame);
        } else {
          poll();
        }
      } catch (error) {
        if (active) {
          showStatus(`AI error: ${error instanceof Error ? error.message : String(error)}`);
          console.error("AI detection error:", error);
        }
      }
    }

    void start();

    return () => {
      active = false;
      if (frameHandle && frameVideo?.cancelVideoFrameCallback) frameVideo.cancelVideoFrameCallback(frameHandle);
      window.clearTimeout(timerId);
      try { model?.close(); } catch { /* already closed */ }
      try { faceDetector?.close(); } catch { /* already closed */ }
    };
  }, [tracking, videoURL, liveCameraActive]);

  // ---- Drawing ----------------------------------------------------------------
  // Runs at the screen refresh rate. Between AI results the box keeps moving along
  // the subject's measured speed, so it doesn't wait for the next detection.
  useEffect(() => {
    if (!tracking || (!videoURL && !liveCameraActive)) return;

    let animationId = 0;
    let active = true;
    let layoutKey = "";

    const render = (now: number) => {
      if (!active) return;
      animationId = requestAnimationFrame(render);
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      const perf = perfRef.current;

      if (video && canvas && ctx && video.videoWidth > 0 && video.videoHeight > 0) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        if (canvas.width !== vw || canvas.height !== vh) {
          canvas.width = vw;
          canvas.height = vh;
        }

        // Pin the canvas exactly over the visible video picture (not the letterbox bars),
        // so boxes line up with the subject on every screen size. Styles are only
        // rewritten when the layout actually changes.
        if (video.style.objectFit !== "contain") video.style.objectFit = "contain";
        const stage = canvas.parentElement as HTMLElement;
        const vr = video.getBoundingClientRect();
        const sr = stage.getBoundingClientRect();
        const key = `${vr.left - sr.left}|${vr.top - sr.top}|${vr.width}|${vr.height}|${vw}|${vh}|${stage.clientLeft}|${stage.clientTop}`;
        if (key !== layoutKey) {
          layoutKey = key;
          if (getComputedStyle(stage).position === "static") stage.style.position = "relative";
          const fit = Math.min(vr.width / vw, vr.height / vh);
          const dw = vw * fit;
          const dh = vh * fit;
          canvas.style.position = "absolute";
          canvas.style.right = "auto";
          canvas.style.bottom = "auto";
          canvas.style.left = `${vr.left - sr.left - stage.clientLeft + (vr.width - dw) / 2}px`;
          canvas.style.top = `${vr.top - sr.top - stage.clientTop + (vr.height - dh) / 2}px`;
          canvas.style.width = `${dw}px`;
          canvas.style.height = `${dh}px`;
        }

        ctx.clearRect(0, 0, vw, vh);
        perf.draws += 1;

        // A paused clip shows the box where it was last seen (no moving ahead).
        const playing = !video.paused;
        const track = trackRef.current;
        let shown: number[] | null = null;
        if (track && (!playing || now - track.lastSeen <= COAST_MS)) {
          shown = predictBox(track, playing ? now : track.t);
        }

        // Show selectable candidates subtly; the locked target uses the stronger color below.
        if (!playing || now - candidatesTimeRef.current < CANDIDATE_MAX_AGE_MS) {
          ctx.save();
          ctx.strokeStyle = "rgba(255,255,255,0.72)";
          ctx.lineWidth = Math.max(1, vw / 900);
          ctx.setLineDash([Math.max(4, vw / 180), Math.max(3, vw / 240)]);
          for (const candidate of candidateBoxesRef.current) {
            const [cx, cy, cw, ch] = candidate.bbox;
            const isCurrentTarget =
              shown !== null && track !== null && candidate.className === track.className.toUpperCase() &&
              Math.hypot(cx + cw / 2 - (shown[0] + shown[2] / 2), cy + ch / 2 - (shown[1] + shown[3] / 2)) <
                Math.max(cw, ch, 20) * 0.45;
            if (!isCurrentTarget) ctx.strokeRect(cx, cy, cw, ch);
          }
          ctx.restore();
        }

        perf.afX = -1;
        perf.afY = -1;
        if (shown && track) {
          const [x, y, width, height] = shown;
          ctx.strokeStyle = boxColorRef.current;
          ctx.lineWidth = Math.max(2, vw / 500);

          // People: draw the eye box when an eye was found confidently very recently,
          // otherwise fall back to the box around the whole person.
          const eye = eyeRef.current;
          if (track.className === "person" && eye.valid && eye.misses < EYE_MISSES_ALLOWED) {
            const size = eye.relSize * width;
            const ex = x + eye.relX * width;
            const ey = y + eye.relY * height;
            ctx.strokeRect(ex - size / 2, ey - size / 2, size, size);
            perf.afX = ex / vw;
            perf.afY = ey / vh;
          } else {
            ctx.strokeRect(x, y, width, height);
            perf.afX = (x + width / 2) / vw;
            perf.afY = (y + height / 2) / vh;
          }
        }
      }

      // Speed readout, refreshed twice a second.
      const readout = perfTextRef.current;
      if (!perf.windowStart) perf.windowStart = now;
      if (now - perf.windowStart >= PERF_UPDATE_MS) {
        const seconds = (now - perf.windowStart) / 1000;
        if (readout) {
          const af = perf.afX >= 0 ? `AF ${Math.round(perf.afX * 100)}%,${Math.round(perf.afY * 100)}%` : "AF —";
          readout.textContent =
            `DET ${(perf.passes / seconds).toFixed(0)} fps · AI ${perf.aiMs.toFixed(0)} ms · EYE ${perf.eyeMs.toFixed(0)} ms\n` +
            `DELAY ${perf.lagMs.toFixed(0)} ms ${perf.lagFromCamera ? "(from capture)" : "(from frame)"} · DRAW ${(perf.draws / seconds).toFixed(0)} fps\n` +
            `${perf.loop} · ${perf.delegate} · crop ${perf.passes ? Math.round((perf.crops / perf.passes) * 100) : 0}% · ${af}`;
        }
        perf.windowStart = now;
        perf.passes = 0;
        perf.crops = 0;
        perf.draws = 0;
      }
    };

    animationId = requestAnimationFrame(render);
    return () => {
      active = false;
      cancelAnimationFrame(animationId);
    };
  }, [tracking, videoURL, liveCameraActive]);

  function selectTargetAtTap(event: ReactMouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    // Convert the tap/click from displayed canvas coordinates to the camera frame.
    const tapX = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const tapY = ((event.clientY - rect.top) / rect.height) * canvas.height;

    // Prefer a detection whose box contains the tap. If the tap is just outside a box,
    // allow the closest nearby candidate to be selected for easier use on a phone.
    const chosen = pickAt(candidateBoxesRef.current, tapX, tapY);

    if (!chosen) {
      // Nothing outlined there. A small or distant subject may still be there, so
      // zoom in on the tapped spot for the next frame or two (not possible on a paused clip).
      const video = videoRef.current;
      if (video && !video.paused) {
        pendingTapRef.current = { x: tapX, y: tapY, t: performance.now(), attempts: 0 };
        showStatus("Looking closer where you tapped…");
      } else {
        showStatus("No detected subject there — tap a visible outlined subject");
      }
      return;
    }

    pendingTapRef.current = null;
    const current = trackRef.current;
    const detection: Detection = { bbox: [...chosen.bbox], class: chosen.className.toLowerCase(), score: chosen.score };
    const sameSubject =
      current !== null &&
      current.className === detection.class &&
      overlapRatio(predictBox(current, candidatesTimeRef.current), detection.bbox) > 0.5;
    if (!sameSubject) {
      trackRef.current = newTrack(detection, candidatesTimeRef.current || performance.now());
      // A new tap starts fresh: forget any eye from the previously selected subject.
      eyeRef.current = emptyEye();
    }
    setTracking(true);
    showStatus(`Tap-selected: ${chosen.className} — tracking locked`);
  }

  async function startLiveCamera() {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        showStatus("Live camera is not supported in this browser. Open APEXTRACK over HTTPS in Safari.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: CAMERA_IDEAL_FPS },
        },
      });
      if (videoURL) URL.revokeObjectURL(videoURL);
      setVideoURL("");
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
      liveStreamRef.current = stream;
      setLiveCameraActive(true);
      setTracking(true);
      showStatus("Live camera connected — starting AI");
    } catch (error) {
      showStatus(`Camera permission failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  function stopLiveCamera() {
    liveStreamRef.current?.getTracks().forEach((track) => track.stop());
    liveStreamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setLiveCameraActive(false);
    setTracking(false);
    showStatus("Live camera stopped");
  }
  // Kept for a future "stop camera" button.
  void stopLiveCamera;

  useEffect(() => {
    return () => {
      if (videoURL) URL.revokeObjectURL(videoURL);
    };
  }, [videoURL]);

  useEffect(() => {
    return () => {
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  function loadVideo(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) {
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
      liveStreamRef.current = null;
      setLiveCameraActive(false);
      if (videoURL) URL.revokeObjectURL(videoURL);
      setVideoURL(URL.createObjectURL(file));
      setTracking(false);
    }
  }

  // Full-screen preview. The preview always fills the screen with CSS (this works on iPhone).
  // Where the browser also allows real full screen (Android, desktop, iPad), we use that too.
  async function enterFullscreen() {
    setFullscreen(true);
    const el = stageRef.current as (HTMLDivElement & { webkitRequestFullscreen?: () => Promise<void> | void }) | null;
    try {
      if (el?.requestFullscreen) await el.requestFullscreen();
      else if (el?.webkitRequestFullscreen) await el.webkitRequestFullscreen();
    } catch {
      // Real full screen isn't available here; the CSS full-screen view is already showing.
    }
  }

  async function exitFullscreen() {
    setFullscreen(false);
    try {
      const doc = document as Document & { webkitFullscreenElement?: Element | null; webkitExitFullscreen?: () => Promise<void> | void };
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (doc.webkitFullscreenElement && doc.webkitExitFullscreen) await doc.webkitExitFullscreen();
    } catch {
      // Nothing to exit.
    }
  }

  // If the person leaves real full screen with the browser's own gesture/key, sync our state.
  useEffect(() => {
    const onChange = () => {
      const doc = document as Document & { webkitFullscreenElement?: Element | null };
      if (!document.fullscreenElement && !doc.webkitFullscreenElement) setFullscreen(false);
    };
    document.addEventListener("fullscreenchange", onChange);
    document.addEventListener("webkitfullscreenchange", onChange);
    return () => {
      document.removeEventListener("fullscreenchange", onChange);
      document.removeEventListener("webkitfullscreenchange", onChange);
    };
  }, []);

  // While full screen: stop the page behind from scrolling, and let Escape close it.
  useEffect(() => {
    if (!fullscreen) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") void exitFullscreen();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [fullscreen]);

  // Nothing to show full screen once the camera/clip is gone.
  useEffect(() => {
    if (fullscreen && !videoURL && !liveCameraActive) void exitFullscreen();
  }, [fullscreen, videoURL, liveCameraActive]);

  return (
    <main className="app">
      <style>{APP_CSS}</style>
      <header className="topbar">
        <div className="brand">
          <span className="brand-icon">A</span>
          <div>
            <h1>APEX<span>TRACK</span></h1>
            <p>MOTORSPORT CAMERA LAB</p>
          </div>
        </div>
        <div className="status"><i /> SYSTEM READY</div>
      </header>

      <section className="hero">
        <p className="eyebrow">AI TRACKING / CAMERA CONTROL</p>
        <h2>Find the <span>racing line.</span></h2>
        <p className="subtitle">
          Your motorsport photography assistant. Built for the Panasonic GH5.
        </p>
      </section>

      <section className="workspace">
        <div className="video-panel">
          <div className="panel-heading">
            <span>01 / LIVE ANALYSIS</span>
            <span className="live-label">
              {liveCameraActive ? "LIVE CAMERA" : videoURL ? "VIDEO LOADED" : "AWAITING INPUT"}
            </span>
          </div>

          <div
            ref={stageRef}
            className={fullscreen ? "video-stage is-fullscreen" : "video-stage"}
          >
            {(videoURL || liveCameraActive) && (
              <button
                type="button"
                className="fs-toggle"
                onClick={() => void (fullscreen ? exitFullscreen() : enterFullscreen())}
                aria-label={fullscreen ? "Exit full screen" : "Open preview full screen"}
              >
                {fullscreen ? "✕ EXIT" : "⛶ FULL SCREEN"}
              </button>
            )}
            {fullscreen && (
              <div className="fs-hud" role="status" aria-live="polite">
                <span className="fs-status">{aiStatus}</span>
                <button
                  type="button"
                  className="fs-track"
                  onClick={() => setTracking(!tracking)}
                  aria-pressed={tracking}
                >
                  TRACKING {tracking ? "ON" : "OFF"}
                </button>
              </div>
            )}
            {(videoURL || liveCameraActive) ? (
              <video
                ref={videoRef}
                src={videoURL || undefined}
                controls={!liveCameraActive}
                muted={liveCameraActive}
                autoPlay={liveCameraActive}
                playsInline
              />
            ) : (
              <div className="empty-state">
                <div className="target-icon">◎</div>
                <h3>Ready for the grid?</h3>
                <p>Use your iPhone camera live, or load a clip.</p>
                <button className="upload-button" type="button" onClick={() => void startLiveCamera()}>
                  USE LIVE CAMERA
                </button>
                <label className="upload-button">
                  SELECT VIDEO
                  <input type="file" accept="video/*" onChange={loadVideo} />
                </label>
              </div>
            )}

            {(videoURL || liveCameraActive) && tracking && (
              <canvas
                ref={canvasRef}
                className="ai-canvas"
                onClick={selectTargetAtTap}
                aria-label="Tap a detected subject to select and track it"
                title="Tap a detected subject to lock tracking"
                style={{ touchAction: "manipulation", cursor: "crosshair", pointerEvents: "auto" }}
              />
            )}

            {SHOW_PERF_HUD && (videoURL || liveCameraActive) && tracking && (
              <div ref={perfTextRef} className="perf-hud" aria-hidden="true">Measuring…</div>
            )}

            <div className="video-footer">
              <span>INPUT: {liveCameraActive ? "LIVE CAMERA" : "LOCAL VIDEO"}</span>
              <span>{liveCameraActive ? "CAMERA ACTIVE" : videoURL ? "CLIP READY" : "NO INPUT"}</span>
            </div>
            <p className="hint" role="status" aria-live="polite" style={{ margin: "8px 0 0", fontSize: "12px" }}>
              {aiStatus}. Tap a visible outlined subject to select it.
            </p>
          </div>
        </div>

        <aside className="controls">
          <div className="panel-heading">02 / TRACKING LAB</div>

          <label className="field-label">AI SUBJECT MODE</label>
          <div className="mode-options subject-options">
            {[
              { type: "Cars", icon: "car" },
              { type: "Planes", icon: "plane" },
              { type: "People", icon: "person" },
              { type: "Animals", icon: "animal" },
              { type: "All subjects", icon: "all" },
            ].map(({ type, icon }) => (
              <button
                key={type}
                className={subjectType === type ? "mode active" : "mode"}
                onClick={() => setSubjectType(type)}
                aria-pressed={subjectType === type}
              >
                <span className="subject-mode-icon" aria-hidden="true">
                  <SubjectIcon kind={icon as SubjectIconKind} />
                </span>
                <span>{type}</span>
              </button>
            ))}
          </div>
          <p className="hint">
            Choose what APEXTRACK detects. Motion tracking remains active for every subject category.
          </p>

          <div className="control-row">
            <label htmlFor="confidence">CONFIDENCE THRESHOLD</label>
            <strong>{confidence}%</strong>
          </div>
          <input
            id="confidence"
            className="range"
            type="range"
            min="10"
            max="95"
            value={confidence}
            onChange={(event) => setConfidence(Number(event.target.value))}
          />
          <div className="range-labels">
            <span>MORE TARGETS</span><span>FEWER FALSE DETECTIONS</span>
          </div>

          <div className="control-row color-control-heading">
            <label htmlFor="box-color">TRACKING BOX COLOR</label>
            <span className="color-preview" style={{ backgroundColor: boxColor }} aria-label="Selected box color" />
          </div>
          <input
            id="box-color"
            className="range color-range"
            type="range"
            min="0"
            max="360"
            step="1"
            value={boxHue}
            onChange={(event) => setBoxHue(Number(event.target.value))}
            aria-label="Tracking box color"
            style={{
              background: "linear-gradient(to right, hsl(0,100%,50%), hsl(60,100%,50%), hsl(120,100%,50%), hsl(180,100%,50%), hsl(240,100%,50%), hsl(300,100%,50%), hsl(360,100%,50%))"
            }}
          />
          <div className="range-labels">
            <span>RED</span><span>GREEN</span><span>BLUE</span>
          </div>

          <div className="divider" />

          <div className="control-row">
            <span>SUBJECT TRACKING</span>
            <button
              className={tracking ? "toggle on" : "toggle"}
              onClick={() => setTracking(!tracking)}
              aria-pressed={tracking}
            >
              {tracking ? "ON" : "OFF"}
            </button>
          </div>
          <p className="hint">
            AI detection runs locally. The selected subject mode filters what it follows; motion tracking remains active. Detection may vary with distance, blur, and occlusion.
          </p>

          <button
            className="primary-button"
            onClick={() => {
              const video = videoRef.current;
              if (video) {
                if (video.paused) {
                  void video.play();
                } else {
                  video.pause();
                }
              }
            }}
          >
            {videoURL ? "PLAY / PAUSE CLIP" : "LOAD RACING FOOTAGE"}
          </button>

          <div className="camera-card">
            <div className="camera-icon">▣</div>
            <div>
              <strong>PANASONIC GH5</strong>
              <p>{liveCameraActive ? "Browser camera connected" : "Browser camera not connected"}</p>
            </div>
            <span className={liveCameraActive ? "online" : "offline"}>{liveCameraActive ? "LIVE" : "OFFLINE"}</span>
          </div>

          <div className="camera-card film-card">
            <div className="camera-icon">◐</div>
            <div>
              <strong>FILM LOOKS</strong>
              <p>Custom color profiles — coming next</p>
            </div>
          </div>
        </aside>
      </section>

      <footer>
        <span>APEXTRACK / DEVELOPMENT BUILD 0.1</span>
        <span>BUILT FOR THE PADDOCK.</span>
      </footer>
    </main>
  );
}
