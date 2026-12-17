import { useEffect, useRef, useState } from "react";
import "./App.css";

type SubjectIconKind = "car" | "plane" | "person" | "animal" | "all";

type Detection = { bbox: number[]; class: string; score: number };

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

/* Phones and small tablets: one column, bigger touch targets */
@media (max-width: 860px) {
  .workspace { display: flex !important; flex-direction: column !important; gap: 16px !important; }
  .video-panel, .controls { width: 100% !important; max-width: 100% !important; min-width: 0 !important; box-sizing: border-box; }
  .topbar { flex-wrap: wrap; gap: 8px; }
  .hero h2 { font-size: clamp(30px, 10vw, 52px) !important; line-height: 1.05 !important; }
  .app button, .upload-button, .toggle, .primary-button, .mode { min-height: 44px; }
}
`;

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

  // Raw AI target, previous target position, and smoothed display position.
  const targetBoxRef = useRef<number[] | null>(null);
  const targetPreviousBoxRef = useRef<number[] | null>(null);
  const smoothedBoxRef = useRef<number[] | null>(null);
  const targetMissesRef = useRef(0);
  const targetLockedRef = useRef(false);
  const targetVisibleRef = useRef(false);
  const targetLabelRef = useRef({ className: "CAR", score: 0 });
  // Eye autofocus for people: raw eye box, smoothed eye box, and frames since last confident eye.
  const eyeBoxRef = useRef<number[] | null>(null);
  const smoothedEyeRef = useRef<number[] | null>(null);
  const eyeMissesRef = useRef(99);
  // Latest eligible detections let the user tap a visible candidate to choose it.
  const candidateBoxesRef = useRef<Array<{ bbox: number[]; className: string; score: number }>>([]);
  const confidenceRef = useRef(60);
  const boxColorRef = useRef("#00FF66");
  const subjectTypeRef = useRef("Cars");

  const [videoURL, setVideoURL] = useState("");
  const [liveCameraActive, setLiveCameraActive] = useState(false);
  const [tracking, setTracking] = useState(false);
  const [confidence, setConfidence] = useState(60);
  const [boxHue, setBoxHue] = useState(145);
  const boxColor = `hsl(${boxHue}, 100%, 50%)`;
  const [subjectType, setSubjectType] = useState("Cars");
  const [aiStatus, setAiStatus] = useState("AI not started");
  const [fullscreen, setFullscreen] = useState(false);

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
    targetBoxRef.current = null;
    targetPreviousBoxRef.current = null;
    smoothedBoxRef.current = null;
    targetMissesRef.current = 0;
    targetLockedRef.current = false;
    targetVisibleRef.current = false;
    targetLabelRef.current = { className: "CAR", score: 0 };
    candidateBoxesRef.current = [];
    eyeBoxRef.current = null;
    smoothedEyeRef.current = null;
    eyeMissesRef.current = 99;
  }, [videoURL, tracking, subjectType]);

  // AI detection updates the target when a new prediction is ready.
  useEffect(() => {
    if (!tracking || (!videoURL && !liveCameraActive)) return;

    let active = true;
    let busy = false;
    // Detectors are loaded only while tracking is on, to keep iPhone memory use down.
    let model: any = null;
    let faceDetector: any = null;
    let fileset: any = null;
    let lastVideoTime = -1;
    let eyeTick = 0;
    const cropCanvas = document.createElement("canvas");

    async function runDetection() {
      try {
        setAiStatus("AI ready — waiting for camera");

        while (active) {
          const video = videoRef.current;

          if (
            video && video.readyState >= 2 && video.videoWidth > 0 && !busy &&
            // Live camera: always analyze. Clips: only analyze frames not yet seen.
            (liveCameraActive || video.currentTime !== lastVideoTime)
          ) {
            busy = true;
            try {
              // Load the subject detector only when tracking is active.
              if (!model) {
                setAiStatus("Loading subject detector...");
                const { FilesetResolver, ObjectDetector } = await import("@mediapipe/tasks-vision");
                fileset = await FilesetResolver.forVisionTasks(WASM_URL);
                const makeOptions = (delegate: "GPU" | "CPU") => ({
                  baseOptions: { modelAssetPath: MODEL_URL, delegate },
                  runningMode: "VIDEO" as const,
                  scoreThreshold: 0.1,
                  maxResults: 15,
                });
                try {
                  model = await ObjectDetector.createFromOptions(fileset, makeOptions("GPU"));
                } catch {
                  model = await ObjectDetector.createFromOptions(fileset, makeOptions("CPU"));
                }
                if (!active) { try { model.close?.(); } catch {} return; }
                setAiStatus("AI loaded — scanning video");
              }

              lastVideoTime = video.currentTime;
              const result = model.detectForVideo(video, performance.now());
              if (!active) break;

              const predictions: Detection[] = (result.detections ?? [])
                .filter((d: any) => d.categories?.length && d.boundingBox)
                .map((d: any) => ({
                  bbox: [d.boundingBox.originX, d.boundingBox.originY, d.boundingBox.width, d.boundingBox.height],
                  class: String(d.categories[0].categoryName ?? ""),
                  score: Number(d.categories[0].score ?? 0),
                }));

              const subjectGroups: Record<string, string[]> = {
                Cars: ["car", "truck", "bus", "motorcycle", "bicycle", "train", "boat"],
                Planes: ["airplane"],
                People: ["person"],
                Animals: [
                  "bird", "cat", "dog", "horse", "sheep", "cow",
                  "elephant", "bear", "zebra", "giraffe"
                ],
                "All subjects": [
                  "car", "truck", "bus", "motorcycle", "bicycle", "train", "boat",
                  "airplane", "person", "bird", "cat", "dog", "horse", "sheep",
                  "cow", "elephant", "bear", "zebra", "giraffe"
                ],
              };
              const allowedClasses = subjectGroups[subjectTypeRef.current] ?? subjectGroups.Cars;
              const subjects = predictions.filter(
                (p) =>
                  allowedClasses.includes(p.class) &&
                  p.score * 100 >= confidenceRef.current
              );
              candidateBoxesRef.current = subjects.map((p) => ({
                bbox: [...p.bbox],
                className: p.class.toUpperCase(),
                score: p.score,
              }));

              let bestSubject: Detection | null = null;
              const previous = targetBoxRef.current;
              const older = targetPreviousBoxRef.current;

              // Only choose the highest-confidence subject before a target has been locked.
              // Once locked, never jump to an unrelated subject just because the target is missed.
              if (!targetLockedRef.current) {
                bestSubject = subjects.reduce<Detection | null>(
                  (best, current) =>
                    best === null || current.score > best.score ? current : best,
                  null
                );
              } else if (previous) {
                // Predict farther ahead after missed detections, instead of searching
                // forever around a stale box when the target moves quickly.
                const misses = targetMissesRef.current;
                const [px, py, pw, ph] = previous;
                let predictedX = px;
                let predictedY = py;

                if (older) {
                  const [ox, oy] = older;
                  const vx = Math.max(-100, Math.min(100, px - ox));
                  const vy = Math.max(-100, Math.min(100, py - oy));
                  const predictionSteps = Math.min(4, misses + 1);
                  predictedX += vx * 0.65 * predictionSteps;
                  predictedY += vy * 0.65 * predictionSteps;
                }

                const targetCenterX = predictedX + pw / 2;
                const targetCenterY = predictedY + ph / 2;
                const targetDiagonal = Math.max(1, Math.hypot(pw, ph));
                const maxRelativeDistance = Math.min(7, 2.8 + misses * 0.12);
                const minSizeRatio = Math.max(0.3, 0.55 - misses * 0.01);
                const maxSizeRatio = Math.min(3.5, 1.8 + misses * 0.04);
                let bestMatch = Infinity;

                for (const candidate of subjects) {
                  // Keep following the same category in every subject mode.
                  if (candidate.class !== targetLabelRef.current.className.toLowerCase()) {
                    continue;
                  }

                  const [x, y, width, height] = candidate.bbox;
                  const centerX = x + width / 2;
                  const centerY = y + height / 2;
                  const centerDistance = Math.hypot(
                    centerX - targetCenterX,
                    centerY - targetCenterY
                  );
                  const relativeDistance = centerDistance / targetDiagonal;

                  const intersectionWidth = Math.max(
                    0,
                    Math.min(x + width, predictedX + pw) - Math.max(x, predictedX)
                  );
                  const intersectionHeight = Math.max(
                    0,
                    Math.min(y + height, predictedY + ph) - Math.max(y, predictedY)
                  );
                  const intersection = intersectionWidth * intersectionHeight;
                  const union = width * height + pw * ph - intersection;
                  const overlap = union > 0 ? intersection / union : 0;

                  const widthRatio = width / Math.max(1, pw);
                  const heightRatio = height / Math.max(1, ph);
                  const plausibleSize =
                    widthRatio >= minSizeRatio &&
                    widthRatio <= maxSizeRatio &&
                    heightRatio >= minSizeRatio &&
                    heightRatio <= maxSizeRatio;

                  if (!plausibleSize) continue;
                  if (relativeDistance > maxRelativeDistance && overlap < 0.03) continue;

                  const matchScore =
                    relativeDistance - overlap * 1.2 - candidate.score * 0.02;
                  if (matchScore < bestMatch) {
                    bestMatch = matchScore;
                    bestSubject = candidate;
                  }
                }
              }

              if (bestSubject) {
                targetPreviousBoxRef.current = previous ? [...previous] : null;
                targetBoxRef.current = [...bestSubject.bbox];
                targetMissesRef.current = 0;
                targetLockedRef.current = true;
                targetVisibleRef.current = true;
                targetLabelRef.current = {
                  className: bestSubject.class.toUpperCase(),
                  score: bestSubject.score,
                };
                // Motion tracking remains enabled for every selected subject category.
                setAiStatus("Target locked");
              } else {
                targetMissesRef.current += 1;
                // Keep the last target coordinates as an anchor, but hide the box when
                // detections are missing. Do not acquire another subject automatically.
                if (targetMissesRef.current >= 2) {
                  targetVisibleRef.current = false;
                }

                // Never leave the AI permanently stuck on a lost target. After a generous
                // grace period, release the stale lock and automatically acquire a new
                // eligible subject on a later detection pass. The detector keeps running.
                if (targetLockedRef.current && targetMissesRef.current >= 40) {
                  targetLockedRef.current = false;
                  targetBoxRef.current = null;
                  targetPreviousBoxRef.current = null;
                  targetVisibleRef.current = false;
                  targetMissesRef.current = 0;
                  setAiStatus("Target lost — automatically searching again");
                } else if (targetLockedRef.current) {
                  if (targetMissesRef.current === 1) {
                    setAiStatus("Target temporarily lost — searching nearby");
                  }
                } else {
                  setAiStatus("AI running — searching for target");
                }
              }

              // ---- Eye autofocus for people -------------------------------------
              // Look for a face inside the locked person's box. If the face detector is
              // at least EYE_CONFIDENCE sure, track the nearer eye; otherwise the person
              // box is drawn instead.
              const personLocked =
                targetLockedRef.current &&
                targetVisibleRef.current &&
                targetBoxRef.current !== null &&
                targetLabelRef.current.className === "PERSON";

              if (!personLocked) {
                eyeBoxRef.current = null;
                eyeMissesRef.current = 99;
              } else if (eyeTick++ % EYE_EVERY_N === 0) {
                let eyeFound = false;
                try {
                  if (!faceDetector) {
                    const { FaceDetector } = await import("@mediapipe/tasks-vision");
                    const faceOptions = (delegate: "GPU" | "CPU") => ({
                      baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate },
                      runningMode: "IMAGE" as const,
                      minDetectionConfidence: 0.5,
                    });
                    try {
                      faceDetector = await FaceDetector.createFromOptions(fileset, faceOptions("GPU"));
                    } catch {
                      faceDetector = await FaceDetector.createFromOptions(fileset, faceOptions("CPU"));
                    }
                    if (!active) { try { faceDetector.close?.(); } catch {} return; }
                  }

                  const [bx, by, bw, bh] = targetBoxRef.current as number[];
                  const cx = Math.max(0, bx);
                  const cy = Math.max(0, by);
                  const cw = Math.min(video.videoWidth - cx, bw);
                  // The face is in the top part of a person's box, so only look there.
                  const ch = Math.min(video.videoHeight - cy, bh * 0.5);

                  if (cw > 24 && ch > 24) {
                    const scale = Math.min(1, 384 / Math.max(cw, ch));
                    cropCanvas.width = Math.max(1, Math.round(cw * scale));
                    cropCanvas.height = Math.max(1, Math.round(ch * scale));
                    cropCanvas
                      .getContext("2d")
                      ?.drawImage(video, cx, cy, cw, ch, 0, 0, cropCanvas.width, cropCanvas.height);

                    const faceResult = faceDetector.detect(cropCanvas);
                    const face = (faceResult.detections ?? [])
                      .filter(
                        (d: any) =>
                          (d.categories?.[0]?.score ?? 0) >= EYE_CONFIDENCE &&
                          (d.keypoints?.length ?? 0) >= 3
                      )
                      .sort((a: any, b: any) => b.categories[0].score - a.categories[0].score)[0];

                    if (face) {
                      const toVideo = (k: any): [number, number] => [cx + k.x * cw, cy + k.y * ch];
                      const [rx, ry] = toVideo(face.keypoints[0]); // person's right eye
                      const [lx, ly] = toVideo(face.keypoints[1]); // person's left eye
                      const [nx, ny] = toVideo(face.keypoints[2]); // nose tip
                      // The eye farther from the nose is the one closer to the camera.
                      const useRight = Math.hypot(rx - nx, ry - ny) >= Math.hypot(lx - nx, ly - ny);
                      const [ex, ey] = useRight ? [rx, ry] : [lx, ly];
                      const size = Math.max(14, Math.hypot(rx - lx, ry - ly) * 0.5);
                      eyeBoxRef.current = [ex - size / 2, ey - size / 2, size, size];
                      eyeMissesRef.current = 0;
                      eyeFound = true;
                    }
                  }
                } catch (faceError) {
                  console.warn("Eye detection issue; using the person box:", faceError);
                }

                if (!eyeFound) eyeMissesRef.current += 1;
                setAiStatus(
                  eyeMissesRef.current < 3 ? "Eye AF locked" : "Person box (eye not confident)"
                );
              }
            } catch (detectionError) {
              // A single transient inference error should not kill the whole tracking loop.
              console.warn("Temporary AI detection issue; continuing:", detectionError);
              if (active) setAiStatus("AI recovering — retrying detection");
            } finally {
              busy = false;
            }
          }

          // Short pause; the loop will wait for inference to finish before starting another.
          await new Promise((resolve) => setTimeout(resolve, 16));
        }
      } catch (error) {
        if (active) {
          setAiStatus(
            `AI error: ${error instanceof Error ? error.message : String(error)}`
          );
          console.error("AI detection error:", error);
        }
      }
    }

    void runDetection();

    return () => {
      active = false;
      try { model?.close?.(); } catch {}
      try { faceDetector?.close?.(); } catch {}
    };
  }, [tracking, videoURL, liveCameraActive]);

  // Draw continuously at the screen refresh rate, between slower AI detections.
  useEffect(() => {
    if (!tracking || (!videoURL && !liveCameraActive)) return;

    let animationId = 0;
    let active = true;

    const render = () => {
      if (!active) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");

      if (video && canvas && ctx && video.videoWidth > 0 && video.videoHeight > 0) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        // Pin the canvas exactly over the visible video picture (not the letterbox bars),
        // so boxes line up with the subject on every screen size.
        video.style.objectFit = "contain";
        const stage = canvas.parentElement as HTMLElement;
        if (getComputedStyle(stage).position === "static") stage.style.position = "relative";
        const vr = video.getBoundingClientRect();
        const sr = stage.getBoundingClientRect();
        const fit = Math.min(vr.width / video.videoWidth, vr.height / video.videoHeight);
        const dw = video.videoWidth * fit;
        const dh = video.videoHeight * fit;
        canvas.style.position = "absolute";
        canvas.style.right = "auto";
        canvas.style.bottom = "auto";
        canvas.style.left = `${vr.left - sr.left - stage.clientLeft + (vr.width - dw) / 2}px`;
        canvas.style.top = `${vr.top - sr.top - stage.clientTop + (vr.height - dh) / 2}px`;
        canvas.style.width = `${dw}px`;
        canvas.style.height = `${dh}px`;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const target = targetVisibleRef.current ? targetBoxRef.current : null;

        // Show selectable candidates subtly; the locked target uses the stronger color below.
        ctx.save();
        ctx.strokeStyle = "rgba(255,255,255,0.72)";
        ctx.lineWidth = Math.max(1, canvas.width / 900);
        ctx.setLineDash([Math.max(4, canvas.width / 180), Math.max(3, canvas.width / 240)]);
        for (const candidate of candidateBoxesRef.current) {
          const [cx, cy, cw, ch] = candidate.bbox;
          const isCurrentTarget = target && candidate.className === targetLabelRef.current.className &&
            Math.hypot((cx + cw / 2) - (target[0] + target[2] / 2), (cy + ch / 2) - (target[1] + target[3] / 2)) < Math.max(cw, ch, 20) * 0.45;
          if (!isCurrentTarget) ctx.strokeRect(cx, cy, cw, ch);
        }
        ctx.restore();

        if (target) {
          const displayed = smoothedBoxRef.current;
          let alpha = 0.5;

          if (displayed) {
            const centerMovement = Math.hypot(
              target[0] + target[2] / 2 - (displayed[0] + displayed[2] / 2),
              target[1] + target[3] / 2 - (displayed[1] + displayed[3] / 2)
            );
            // Respond more quickly to larger changes, while filtering small jitter.
            if (centerMovement > 35) alpha = 0.85;
            else if (centerMovement > 12) alpha = 0.7;
          }

          const smoothBox = displayed
            ? target.map((value, index) => displayed[index] + (value - displayed[index]) * alpha)
            : [...target];
          smoothedBoxRef.current = smoothBox;

          const [x, y, width, height] = smoothBox;
          ctx.strokeStyle = boxColorRef.current;
          ctx.lineWidth = Math.max(2, canvas.width / 500);

          // People: draw the eye box when an eye was found confidently very recently,
          // otherwise fall back to the box around the whole person.
          const eye = eyeBoxRef.current;
          const eyeActive =
            !!eye && targetLabelRef.current.className === "PERSON" && eyeMissesRef.current < 3;
          if (eye && eyeActive) {
            const shown = smoothedEyeRef.current;
            const eyeSmooth = shown
              ? eye.map((value, index) => shown[index] + (value - shown[index]) * 0.6)
              : [...eye];
            smoothedEyeRef.current = eyeSmooth;
            ctx.strokeRect(eyeSmooth[0], eyeSmooth[1], eyeSmooth[2], eyeSmooth[3]);
          } else {
            smoothedEyeRef.current = null;
            ctx.strokeRect(x, y, width, height);
          }
        } else {
          smoothedBoxRef.current = null;
          smoothedEyeRef.current = null;
        }
      }

      animationId = requestAnimationFrame(render);
    };

    animationId = requestAnimationFrame(render);
    return () => {
      active = false;
      cancelAnimationFrame(animationId);
    };
  }, [tracking, videoURL, liveCameraActive]);

  function selectTargetAtTap(event: React.MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    // Convert the tap/click from displayed canvas coordinates to the camera frame.
    const tapX = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const tapY = ((event.clientY - rect.top) / rect.height) * canvas.height;
    const candidates = candidateBoxesRef.current;

    // Prefer a detection whose box contains the tap. If the tap is just outside a box,
    // allow the closest nearby candidate to be selected for easier use on a phone.
    let chosen = candidates.find(({ bbox }) =>
      tapX >= bbox[0] && tapX <= bbox[0] + bbox[2] &&
      tapY >= bbox[1] && tapY <= bbox[1] + bbox[3]
    );
    if (!chosen && candidates.length) {
      let bestDistance = Infinity;
      for (const candidate of candidates) {
        const [x, y, width, height] = candidate.bbox;
        const distance = Math.hypot(tapX - (x + width / 2), tapY - (y + height / 2));
        const tapTolerance = Math.max(45, Math.hypot(width, height) * 0.35);
        if (distance <= tapTolerance && distance < bestDistance) {
          chosen = candidate;
          bestDistance = distance;
        }
      }
    }

    if (!chosen) {
      setAiStatus("No detected subject there — tap a visible outlined subject");
      return;
    }

    targetPreviousBoxRef.current = targetBoxRef.current ? [...targetBoxRef.current] : null;
    targetBoxRef.current = [...chosen.bbox];
    smoothedBoxRef.current = [...chosen.bbox];
    targetMissesRef.current = 0;
    targetLockedRef.current = true;
    targetVisibleRef.current = true;
    targetLabelRef.current = { className: chosen.className, score: chosen.score };
    // A new tap starts fresh: forget any eye from the previously selected subject.
    eyeBoxRef.current = null;
    smoothedEyeRef.current = null;
    eyeMissesRef.current = 99;
    setTracking(true);
    setAiStatus(`Tap-selected: ${chosen.className} — tracking locked`);
  }

  async function startLiveCamera() {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        setAiStatus("Live camera is not supported in this browser. Open APEXTRACK over HTTPS in Safari.");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      if (videoURL) URL.revokeObjectURL(videoURL);
      setVideoURL("");
      liveStreamRef.current?.getTracks().forEach((track) => track.stop());
      liveStreamRef.current = stream;
      setLiveCameraActive(true);
      setTracking(true);
      setAiStatus("Live camera connected — starting AI");
    } catch (error) {
      setAiStatus(`Camera permission failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  function stopLiveCamera() {
    liveStreamRef.current?.getTracks().forEach((track) => track.stop());
    liveStreamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setLiveCameraActive(false);
    setTracking(false);
    setAiStatus("Live camera stopped");
  }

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

  function loadVideo(event: React.ChangeEvent<HTMLInputElement>) {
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
    const el = stageRef.current as any;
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
      const doc = document as any;
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (doc.webkitFullscreenElement) await doc.webkitExitFullscreen();
    } catch {
      // Nothing to exit.
    }
  }

  // If the person leaves real full screen with the browser's own gesture/key, sync our state.
  useEffect(() => {
    const onChange = () => {
      const doc = document as any;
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
              if (videoRef.current) {
                if (videoRef.current.paused) {
                  void videoRef.current.play();
                } else {
                  videoRef.current.pause();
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
