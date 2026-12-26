/**
 * BioLens MediaPipe Tasks Vision Manager
 * Loads FaceLandmarker (478 pts + blendshapes + 3D matrix),
 * PoseLandmarker (33 pts), and HandLandmarker (21 pts x 2) on-device.
 */

const MEDIAPIPE_BUNDLE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';

const MODEL_URLS = {
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  pose: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
};

export class VisionEngine {
  constructor() {
    this.visionLib = null;
    this.fileset = null;
    this.faceLandmarker = null;
    this.poseLandmarker = null;
    this.handLandmarker = null;
    this.runningMode = 'VIDEO';
    this.ready = false;
    this.delegate = 'GPU';
  }

  async init(onProgress = () => {}) {
    if (this.ready) return;

    onProgress(10, 'กำลังโหลดไลบรารี MediaPipe Vision...');
    this.visionLib = await import(MEDIAPIPE_BUNDLE);
    const { FilesetResolver, FaceLandmarker, PoseLandmarker, HandLandmarker } = this.visionLib;

    onProgress(28, 'กำลังเตรียม WebAssembly Runtime...');
    this.fileset = await FilesetResolver.forVisionTasks(WASM_ROOT);

    const createWithFallback = async (createFn, label, pct) => {
      onProgress(pct, `กำลังโหลดโมเดล ${label}...`);
      try {
        return await createFn('GPU');
      } catch (gpuErr) {
        console.warn(`[VisionEngine] GPU delegate failed for ${label}, falling back to CPU:`, gpuErr);
        this.delegate = 'CPU';
        return await createFn('CPU');
      }
    };

    this.faceLandmarker = await createWithFallback(
      (delegate) =>
        FaceLandmarker.createFromOptions(this.fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.face, delegate },
          runningMode: this.runningMode,
          numFaces: 4,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true
        }),
      'ตรวจจับใบหน้า (478 จุด)',
      45
    );

    this.poseLandmarker = await createWithFallback(
      (delegate) =>
        PoseLandmarker.createFromOptions(this.fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.pose, delegate },
          runningMode: this.runningMode,
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5
        }),
      'ตรวจจับรูปร่าง (33 จุด)',
      70
    );

    this.handLandmarker = await createWithFallback(
      (delegate) =>
        HandLandmarker.createFromOptions(this.fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.hand, delegate },
          runningMode: this.runningMode,
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5
        }),
      'ตรวจจับมือ (21 จุด)',
      90
    );

    this.ready = true;
    onProgress(100, 'พร้อมตรวจจับแล้ว');
  }

  async setRunningMode(mode) {
    if (!this.ready || this.runningMode === mode) return;
    this.runningMode = mode;
    await Promise.all([
      this.faceLandmarker?.setOptions({ runningMode: mode }),
      this.poseLandmarker?.setOptions({ runningMode: mode }),
      this.handLandmarker?.setOptions({ runningMode: mode })
    ]);
  }

  detectVideoFrame(videoEl, timestampMs, activeLayers) {
    if (!this.ready || this.runningMode !== 'VIDEO') return { face: null, pose: null, hands: null };
    const results = { face: null, pose: null, hands: null };

    if (activeLayers.face && this.faceLandmarker) {
      results.face = this.faceLandmarker.detectForVideo(videoEl, timestampMs);
    }
    if (activeLayers.pose && this.poseLandmarker) {
      results.pose = this.poseLandmarker.detectForVideo(videoEl, timestampMs);
    }
    if (activeLayers.hands && this.handLandmarker) {
      results.hands = this.handLandmarker.detectForVideo(videoEl, timestampMs);
    }
    return results;
  }

  detectImage(imageEl, activeLayers) {
    if (!this.ready || this.runningMode !== 'IMAGE') return { face: null, pose: null, hands: null };
    const results = { face: null, pose: null, hands: null };

    if (activeLayers.face && this.faceLandmarker) {
      results.face = this.faceLandmarker.detect(imageEl);
    }
    if (activeLayers.pose && this.poseLandmarker) {
      results.pose = this.poseLandmarker.detect(imageEl);
    }
    if (activeLayers.hands && this.handLandmarker) {
      results.hands = this.handLandmarker.detect(imageEl);
    }
    return results;
  }
}
