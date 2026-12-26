/**
 * BioLens MediaPipe Tasks Vision Manager (High-Accuracy 2-Stage Full Suite)
 * Loads:
 *  - FaceLandmarker (478 pts + blendshapes + 3D matrix)
 *  - Secondary Pose-Guided ROI FaceLandmarker (automatically zooms into distant
 *    full-body heads when someone stands far from the iPad camera!)
 *  - PoseLandmarker FULL (33 pts — high precision arms, legs, torso)
 *  - HandLandmarker (21 pts x 2)
 */

const MEDIAPIPE_BUNDLE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';

const MODEL_URLS = {
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  poseFull: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  poseLite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  hand: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
};

const ROI_SIZE = 320;

export class VisionEngine {
  constructor() {
    this.visionLib = null;
    this.fileset = null;
    this.faceLandmarker = null;
    this.faceRoiLandmarker = null;
    this.poseLandmarker = null;
    this.handLandmarker = null;
    this.runningMode = 'VIDEO';
    this.ready = false;
    this.delegate = 'GPU';
    this.poseModelQuality = 'FULL';

    // Reusable offscreen canvas for 2-stage Pose-guided distant head zoom
    this.roiCanvas = document.createElement('canvas');
    this.roiCanvas.width = ROI_SIZE;
    this.roiCanvas.height = ROI_SIZE;
    this.roiCtx = this.roiCanvas.getContext('2d');
  }

  async init(onProgress = () => {}) {
    if (this.ready) return;

    onProgress(10, 'กำลังโหลดไลบรารี MediaPipe Vision...');
    this.visionLib = await import(MEDIAPIPE_BUNDLE);
    const { FilesetResolver, FaceLandmarker, PoseLandmarker, HandLandmarker } = this.visionLib;

    onProgress(22, 'กำลังเตรียม WebAssembly Runtime...');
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
          minFaceDetectionConfidence: 0.38,
          minFacePresenceConfidence: 0.42,
          minTrackingConfidence: 0.5,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true
        }),
      'ตรวจจับใบหน้าความแม่นยำสูง (478 จุด)',
      38
    );

    // Secondary IMAGE-mode FaceLandmarker for automatic distant-head ROI zoom
    this.faceRoiLandmarker = await createWithFallback(
      (delegate) =>
        FaceLandmarker.createFromOptions(this.fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.face, delegate },
          runningMode: 'IMAGE',
          numFaces: 1,
          minFaceDetectionConfidence: 0.32,
          minFacePresenceConfidence: 0.35,
          minTrackingConfidence: 0.4,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true
        }),
      'ระบบซูมตรวจจับใบหน้าระยะไกล (ROI)',
      54
    );

    try {
      this.poseLandmarker = await createWithFallback(
        (delegate) =>
          PoseLandmarker.createFromOptions(this.fileset, {
            baseOptions: { modelAssetPath: MODEL_URLS.poseFull, delegate },
            runningMode: this.runningMode,
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.55
          }),
        'ตรวจจับร่างกายละเอียด (Full 33 จุด)',
        72
      );
      this.poseModelQuality = 'FULL';
    } catch (poseErr) {
      console.warn('[VisionEngine] Full Pose model failed, falling back to Lite:', poseErr);
      this.poseModelQuality = 'LITE';
      this.poseLandmarker = await createWithFallback(
        (delegate) =>
          PoseLandmarker.createFromOptions(this.fileset, {
            baseOptions: { modelAssetPath: MODEL_URLS.poseLite, delegate },
            runningMode: this.runningMode,
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5
          }),
        'ตรวจจับร่างกาย (Lite 33 จุด)',
        76
      );
    }

    this.handLandmarker = await createWithFallback(
      (delegate) =>
        HandLandmarker.createFromOptions(this.fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.hand, delegate },
          runningMode: this.runningMode,
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.55
        }),
      'ตรวจจับมือและนิ้ว (21 จุด × 2)',
      90
    );

    this.ready = true;
    onProgress(100, 'พร้อมตรวจจับความแม่นยำสูงแล้ว');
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

  /**
   * 2-Stage Pose-Guided Head Zoom:
   * When someone stands full-body far from the camera, primary FaceLandmarker
   * may miss the small face. Use Pose head landmarks (nose/ears/shoulders) to
   * crop & zoom into the head region, run FaceLandmarker on the zoomed crop,
   * and project all 478 landmarks back onto full-frame normalized coordinates.
   */
  _detectDistantFaceViaPoseRoi(sourceEl, srcW, srcH, poseResult) {
    if (!this.faceRoiLandmarker || !poseResult?.landmarks?.length || !srcW || !srcH) {
      return null;
    }
    const p = poseResult.landmarks[0];
    const nose = p[0];
    if (!nose || (nose.visibility ?? 1) < 0.45) return null;

    const earL = p[7], earR = p[8];
    const shL = p[11], shR = p[12];

    const earSpan =
      earL && earR
        ? Math.hypot((earL.x - earR.x) * srcW, (earL.y - earR.y) * srcH)
        : 0;
    const shSpan =
      shL && shR
        ? Math.hypot((shL.x - shR.x) * srcW, (shL.y - shR.y) * srcH)
        : 0;

    const cropSide = Math.round(
      Math.max(earSpan * 3.1, shSpan * 1.15, Math.min(srcW, srcH) * 0.22)
    );
    const clampedSide = Math.min(cropSide, Math.min(srcW, srcH));
    const cx = nose.x * srcW;
    const cy = nose.y * srcH;
    const cropX = Math.max(0, Math.min(srcW - clampedSide, cx - clampedSide * 0.5));
    const cropY = Math.max(0, Math.min(srcH - clampedSide, cy - clampedSide * 0.48));

    this.roiCtx.clearRect(0, 0, ROI_SIZE, ROI_SIZE);
    this.roiCtx.drawImage(sourceEl, cropX, cropY, clampedSide, clampedSide, 0, 0, ROI_SIZE, ROI_SIZE);

    const roiRes = this.faceRoiLandmarker.detect(this.roiCanvas);
    if (!roiRes?.faceLandmarks?.length) return null;

    const zScale = clampedSide / srcW;
    const mappedFaces = roiRes.faceLandmarks.map((faceLm) =>
      faceLm.map((pt) => ({
        x: (cropX + pt.x * clampedSide) / srcW,
        y: (cropY + pt.y * clampedSide) / srcH,
        z: (pt.z || 0) * zScale
      }))
    );

    return {
      ...roiRes,
      faceLandmarks: mappedFaces,
      usedRoiZoom: true
    };
  }

  detectVideoFrame(videoEl, timestampMs, activeLayers) {
    if (!this.ready || this.runningMode !== 'VIDEO') return { face: null, pose: null, hands: null };
    const results = { face: null, pose: null, hands: null };

    if (activeLayers.pose && this.poseLandmarker) {
      results.pose = this.poseLandmarker.detectForVideo(videoEl, timestampMs);
    }
    if (activeLayers.face && this.faceLandmarker) {
      results.face = this.faceLandmarker.detectForVideo(videoEl, timestampMs);
      if (!results.face?.faceLandmarks?.length && results.pose?.landmarks?.length) {
        results.face = this._detectDistantFaceViaPoseRoi(
          videoEl,
          videoEl.videoWidth,
          videoEl.videoHeight,
          results.pose
        );
      }
    }
    if (activeLayers.hands && this.handLandmarker) {
      results.hands = this.handLandmarker.detectForVideo(videoEl, timestampMs);
    }
    return results;
  }

  detectImage(imageEl, activeLayers) {
    if (!this.ready || this.runningMode !== 'IMAGE') return { face: null, pose: null, hands: null };
    const results = { face: null, pose: null, hands: null };

    if (activeLayers.pose && this.poseLandmarker) {
      results.pose = this.poseLandmarker.detect(imageEl);
    }
    if (activeLayers.face && this.faceLandmarker) {
      results.face = this.faceLandmarker.detect(imageEl);
      if (!results.face?.faceLandmarks?.length && results.pose?.landmarks?.length) {
        results.face = this._detectDistantFaceViaPoseRoi(
          imageEl,
          imageEl.naturalWidth,
          imageEl.naturalHeight,
          results.pose
        );
      }
    }
    if (activeLayers.hands && this.handLandmarker) {
      results.hands = this.handLandmarker.detect(imageEl);
    }
    return results;
  }
}
