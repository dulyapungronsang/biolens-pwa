/**
 * BioLens v3 High-Accuracy On-Device Face Recognition & Local IndexedDB Storage
 * Combines:
 *  1. 3D Anthropometric Landmark Distance Ratios (56-dim, pose-normalized)
 *  2. Scale-Invariant 3D Facial Geometry Angles (16-dim)
 *  3. 24x24 Eye-Aligned Z-Normalized Luminance Patch (576-dim)
 *  4. 24x24 Eye-Aligned Sobel Edge Structural Descriptor (576-dim, illumination-invariant)
 * Includes Face Quality scoring, centroid + top-k multi-sample matching,
 * and seamless backward compatibility with v1 saved faces.
 */

import { dist3D, angleDeg3D, midpoint } from './geometry.js';

const DB_NAME = 'BiometricVisionFaceDB';
const DB_VERSION = 1;
const STORE_NAME = 'faces';
const MAX_SAMPLES_PER_FACE = 10;

// 52 high-discrimination anthropometric landmark pairs across eyes, brows, nose, mouth, jaw, cheeks
const GEOM_PAIRS = [
  [33, 133], [362, 263], [133, 362], [33, 263],
  [159, 145], [386, 374], [33, 70], [133, 107],
  [362, 336], [263, 300], [105, 159], [334, 386],
  [70, 107], [336, 300], [107, 336], [105, 334],
  [168, 1], [168, 2], [1, 2], [129, 358],
  [1, 129], [1, 358], [6, 129], [6, 358],
  [61, 291], [0, 17], [13, 14], [2, 0],
  [17, 152], [1, 61], [1, 291], [2, 61],
  [2, 291], [33, 61], [263, 291], [133, 61],
  [362, 291], [234, 454], [172, 397], [54, 284],
  [10, 152], [10, 168], [168, 152], [234, 152],
  [454, 152], [172, 152], [397, 152], [234, 172],
  [454, 397], [234, 1], [454, 1], [136, 365]
];

// 16 scale-invariant 3D interior angles capturing jaw shape, brow arch, eye slant, nose & mouth structure
const GEOM_ANGLE_TRIPLETS = [
  [234, 172, 152], // Left jaw angle
  [454, 397, 152], // Right jaw angle
  [172, 152, 397], // Chin apex angle
  [234, 152, 454], // Cheek-chin triangle
  [54, 10, 284],   // Forehead arch
  [70, 105, 107],  // Left eyebrow arch
  [336, 334, 300], // Right eyebrow arch
  [33, 159, 133],  // Left upper eyelid arch
  [362, 386, 263], // Right upper eyelid arch
  [168, 1, 2],     // Nose tip protrusion angle
  [129, 1, 358],   // Nose wing flare angle
  [61, 0, 291],    // Upper lip bow angle
  [61, 17, 291],   // Lower lip curve angle
  [33, 1, 263],    // Eye-nose bridge triangle
  [61, 152, 291],  // Mouth-chin proportion angle
  [133, 168, 362]  // Inter-eye bridge angle
];

const PATCH_SIZE = 24;
const patchCanvas = document.createElement('canvas');
patchCanvas.width = PATCH_SIZE;
patchCanvas.height = PATCH_SIZE;
const patchCtx = patchCanvas.getContext('2d', { willReadFrequently: true });

const thumbCanvas = document.createElement('canvas');
thumbCanvas.width = 160;
thumbCanvas.height = 160;
const thumbCtx = thumbCanvas.getContext('2d');

function normalizeVector(arr) {
  let sumSq = 0;
  for (let i = 0; i < arr.length; i++) sumSq += arr[i] * arr[i];
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-8) return arr.map(() => 0);
  return arr.map((v) => v / norm);
}

function cosineSim(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function averageVectors(vecs) {
  if (!vecs || vecs.length === 0) return null;
  const len = vecs[0].length;
  const out = new Array(len).fill(0);
  let count = 0;
  for (const v of vecs) {
    if (!v || v.length !== len) continue;
    for (let i = 0; i < len; i++) out[i] += v[i];
    count++;
  }
  if (count === 0) return null;
  return normalizeVector(out);
}

/**
 * Evaluate face pose/resolution quality (0..100) for accurate recognition
 */
export function evaluateFaceQuality(faceAnalysis) {
  if (!faceAnalysis) return { score: 0, label: 'ไม่พบใบหน้า', good: false };
  const { headPose, ipd } = faceAnalysis;
  const yawPenalty = Math.min(45, Math.max(0, Math.abs(headPose.yaw) - 8) * 1.4);
  const pitchPenalty = Math.min(35, Math.max(0, Math.abs(headPose.pitch) - 10) * 1.3);
  const rollPenalty = Math.min(25, Math.max(0, Math.abs(headPose.roll) - 10) * 1.1);
  const sizePenalty = ipd < 36 ? (36 - ipd) * 1.2 : 0;

  const score = Math.round(Math.max(0, Math.min(100, 100 - yawPenalty - pitchPenalty - rollPenalty - sizePenalty)));
  let label = 'มุมหน้าคมชัดมาก';
  if (ipd < 36) label = 'ขยับเข้าใกล้กล้องอีกนิด';
  else if (Math.abs(headPose.yaw) > 22) label = 'หันหน้าตรงเพื่อความแม่นยำ';
  else if (Math.abs(headPose.pitch) > 20) label = 'ตั้งศีรษะตรงระดับกล้อง';
  else if (score < 78) label = 'คุณภาพปานกลาง';

  return { score, label, good: score >= 74 };
}

/**
 * Extract 3D pose-invariant anthropometric distance descriptor (56-dim)
 */
export function extractGeometricDescriptor(lm) {
  const lEye = lm[468] || midpoint(lm[33], lm[133]);
  const rEye = lm[473] || midpoint(lm[362], lm[263]);
  const scaleEye = Math.max(dist3D(lEye, rEye), 1e-4);
  const scaleHeight = Math.max(dist3D(lm[10], lm[152]), 1e-4);
  const scale = (scaleEye + scaleHeight * 0.42) * 0.5;

  const raw = [];
  for (const [a, b] of GEOM_PAIRS) {
    raw.push(dist3D(lm[a], lm[b]) / scale);
  }

  const eyeMid = midpoint(lEye, rEye);
  raw.push(((eyeMid.z || 0) - (lm[1].z || 0)) / scale);
  raw.push(((eyeMid.z || 0) - (lm[152].z || 0)) / scale);
  raw.push((((lm[234].z || 0) + (lm[454].z || 0)) * 0.5 - (lm[1].z || 0)) / scale);
  raw.push(((lm[0].z || 0) - (lm[17].z || 0)) / scale);

  const mean = raw.reduce((s, v) => s + v, 0) / raw.length;
  return normalizeVector(raw.map((v) => v - mean));
}

/**
 * Extract 16-dim scale-invariant 3D facial geometry angles
 */
export function extractAngleDescriptor(lm) {
  const raw = GEOM_ANGLE_TRIPLETS.map(([a, b, c]) => angleDeg3D(lm[a], lm[b], lm[c]) / 180);
  const mean = raw.reduce((s, v) => s + v, 0) / raw.length;
  return normalizeVector(raw.map((v) => v - mean));
}

/**
 * Extract illumination-normalized 24x24 luminance + Sobel edge descriptors
 */
export function extractAppearanceDescriptor(sourceEl, lm, srcW, srcH) {
  if (!sourceEl || !srcW || !srcH) return null;

  const lEye = lm[468] || midpoint(lm[33], lm[133]);
  const rEye = lm[473] || midpoint(lm[362], lm[263]);
  const nose = lm[1];
  const dx = (rEye.x - lEye.x) * srcW;
  const dy = (rEye.y - lEye.y) * srcH;
  const eyeDist = Math.hypot(dx, dy);
  if (eyeDist < 12) return null;

  const angle = Math.atan2(dy, dx);
  const cx = ((lEye.x + rEye.x) * 0.35 + nose.x * 0.3) * srcW;
  const cy = ((lEye.y + rEye.y) * 0.35 + nose.y * 0.3) * srcH;
  const cropSpan = eyeDist * 2.2;

  patchCtx.save();
  patchCtx.clearRect(0, 0, PATCH_SIZE, PATCH_SIZE);
  patchCtx.translate(PATCH_SIZE * 0.5, PATCH_SIZE * 0.5);
  patchCtx.rotate(-angle);
  const scale = PATCH_SIZE / cropSpan;
  patchCtx.scale(scale, scale);
  patchCtx.drawImage(sourceEl, -cx, -cy, srcW, srcH);
  patchCtx.restore();

  const imgData = patchCtx.getImageData(0, 0, PATCH_SIZE, PATCH_SIZE).data;
  const n = PATCH_SIZE * PATCH_SIZE;
  const gray = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const lum = 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
    gray[i] = lum;
    sum += lum;
  }
  const mean = sum / n;
  const centeredGray = gray.map((v) => v - mean);
  const app24 = normalizeVector(centeredGray);

  // Compute Sobel gradient magnitude (illumination-invariant structural edges)
  const edges = new Array(n).fill(0);
  let edgeSum = 0;
  for (let y = 1; y < PATCH_SIZE - 1; y++) {
    for (let x = 1; x < PATCH_SIZE - 1; x++) {
      const i = y * PATCH_SIZE + x;
      const gx =
        -gray[i - PATCH_SIZE - 1] + gray[i - PATCH_SIZE + 1]
        - 2 * gray[i - 1] + 2 * gray[i + 1]
        - gray[i + PATCH_SIZE - 1] + gray[i + PATCH_SIZE + 1];
      const gy =
        -gray[i - PATCH_SIZE - 1] - 2 * gray[i - PATCH_SIZE] - gray[i - PATCH_SIZE + 1]
        + gray[i + PATCH_SIZE - 1] + 2 * gray[i + PATCH_SIZE] + gray[i + PATCH_SIZE + 1];
      const mag = Math.hypot(gx, gy);
      edges[i] = mag;
      edgeSum += mag;
    }
  }
  const edgeMean = edgeSum / n;
  const edges24 = normalizeVector(edges.map((v) => v - edgeMean));

  return { app24, edges24 };
}

/**
 * Build full v3 biometric face descriptor bundle
 */
export function extractFullFaceDescriptor(sourceEl, lm, srcW, srcH) {
  const geom = extractGeometricDescriptor(lm);
  const angles = extractAngleDescriptor(lm);
  const visual = extractAppearanceDescriptor(sourceEl, lm, srcW, srcH);
  return {
    v: 2,
    geom,
    angles,
    app24: visual?.app24 || null,
    edges24: visual?.edges24 || null
  };
}

/**
 * Create a clean cropped thumbnail data URL for the saved face card
 */
export function captureFaceThumbnail(sourceEl, bbox, srcW, srcH, mirrored = false) {
  const padX = bbox.width * 0.28;
  const padY = bbox.height * 0.32;
  const sx = Math.max(0, (bbox.minX - padX) * srcW);
  const sy = Math.max(0, (bbox.minY - padY) * srcH);
  const sw = Math.min(srcW - sx, (bbox.width + padX * 2) * srcW);
  const sh = Math.min(srcH - sy, (bbox.height + padY * 2) * srcH);

  const side = Math.max(sw, sh, 20);
  const cx = sx + sw * 0.5;
  const cy = sy + sh * 0.5;
  const sqX = Math.max(0, Math.min(srcW - side, cx - side * 0.5));
  const sqY = Math.max(0, Math.min(srcH - side, cy - side * 0.5));
  const sqSide = Math.min(side, srcW - sqX, srcH - sqY);

  thumbCtx.save();
  thumbCtx.clearRect(0, 0, 160, 160);
  if (mirrored) {
    thumbCtx.translate(160, 0);
    thumbCtx.scale(-1, 1);
  }
  thumbCtx.drawImage(sourceEl, sqX, sqY, sqSide, sqSide, 0, 0, 160, 160);
  thumbCtx.restore();

  return thumbCanvas.toDataURL('image/jpeg', 0.85);
}

/**
 * Compute calibrated multi-modal hybrid similarity score (0..100).
 * Seamlessly supports both v2 (4-channel) and legacy v1 stored samples.
 */
export function compareHybrid(liveDesc, sample) {
  if (!liveDesc || !sample) return 0;

  // Channel 1: 3D Anthropometric Ratios (56-dim, present in v1 & v2)
  const gSim = cosineSim(liveDesc.geom, sample.geom);
  const gCalib = Math.max(0, Math.min(1, (gSim - 0.82) / 0.175));

  let weightedSum = gCalib * 0.28;
  let weightTotal = 0.28;

  // Channel 2: 3D Facial Angles (16-dim, v2)
  if (liveDesc.angles && sample.angles) {
    const angSim = cosineSim(liveDesc.angles, sample.angles);
    const angCalib = Math.max(0, Math.min(1, (angSim - 0.80) / 0.195));
    weightedSum += angCalib * 0.22;
    weightTotal += 0.22;
  }

  // Channel 3: 24x24 Aligned Luminance (v2) or legacy 16x16 app (v1)
  if (liveDesc.app24 && sample.app24) {
    const aSim = cosineSim(liveDesc.app24, sample.app24);
    const aCalib = Math.max(0, Math.min(1, (aSim - 0.22) / 0.72));
    weightedSum += aCalib * 0.25;
    weightTotal += 0.25;
  } else if (liveDesc.app && sample.app) {
    const aSim = cosineSim(liveDesc.app, sample.app);
    const aCalib = Math.max(0, Math.min(1, (aSim - 0.18) / 0.74));
    weightedSum += aCalib * 0.32;
    weightTotal += 0.32;
  }

  // Channel 4: 24x24 Sobel Structural Edges (illumination-invariant, v2)
  if (liveDesc.edges24 && sample.edges24) {
    const eSim = cosineSim(liveDesc.edges24, sample.edges24);
    const eCalib = Math.max(0, Math.min(1, (eSim - 0.18) / 0.74));
    weightedSum += eCalib * 0.25;
    weightTotal += 0.25;
  }

  return (weightedSum / weightTotal) * 100;
}

function buildCentroid(samples) {
  if (!samples || samples.length < 2) return null;
  const geom = averageVectors(samples.map((s) => s.geom).filter(Boolean));
  const angles = averageVectors(samples.map((s) => s.angles).filter(Boolean));
  const app24 = averageVectors(samples.map((s) => s.app24).filter(Boolean));
  const edges24 = averageVectors(samples.map((s) => s.edges24).filter(Boolean));
  return { geom, angles, app24, edges24 };
}

export class FaceRegistryDB {
  constructor() {
    this.db = null;
    this.faces = [];
    this.centroids = new Map();
    this.threshold = 75;
  }

  async init() {
    const savedThreshold = localStorage.getItem('biolens_recog_threshold');
    if (savedThreshold) {
      const parsed = Number(savedThreshold);
      if (parsed >= 55 && parsed <= 92) this.threshold = parsed;
    }

    try {
      this.db = await new Promise((resolve, reject) => {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME, { keyPath: 'id' });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      await this.reload();
    } catch (err) {
      console.warn('[FaceRegistryDB] IndexedDB unavailable, using localStorage fallback:', err);
      const raw = localStorage.getItem('biolens_faces_fallback');
      this.faces = raw ? JSON.parse(raw) : [];
      this._rebuildCentroids();
    }
    return this.faces;
  }

  _rebuildCentroids() {
    this.centroids.clear();
    for (const f of this.faces) {
      const c = buildCentroid(f.samples);
      if (c) this.centroids.set(f.id, c);
    }
  }

  setThreshold(val) {
    this.threshold = Math.max(55, Math.min(92, Number(val)));
    localStorage.setItem('biolens_recog_threshold', String(this.threshold));
  }

  async reload() {
    if (!this.db) return this.faces;
    this.faces = await new Promise((resolve, reject) => {
      const tx = this.db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    this.faces.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    this._rebuildCentroids();
    return this.faces;
  }

  async _putRecord(record) {
    if (this.db) {
      await new Promise((resolve, reject) => {
        const tx = this.db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).put(record);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      await this.reload();
    } else {
      const idx = this.faces.findIndex((f) => f.id === record.id);
      if (idx >= 0) this.faces[idx] = record;
      else this.faces.unshift(record);
      this._rebuildCentroids();
      localStorage.setItem('biolens_faces_fallback', JSON.stringify(this.faces));
    }
    return record;
  }

  async addNewFace({ name, note = '', thumbnail, faceShape = '', descriptor }) {
    const now = Date.now();
    const record = {
      id: `face_${now}_${Math.random().toString(36).slice(2, 7)}`,
      name: name.trim(),
      note: note.trim(),
      thumbnail,
      faceShape,
      samples: [descriptor],
      createdAt: now,
      updatedAt: now
    };
    return this._putRecord(record);
  }

  async addSampleToFace(id, descriptor, newThumbnail = null) {
    const existing = this.faces.find((f) => f.id === id);
    if (!existing) throw new Error('ไม่พบรายชื่อนี้');
    const samples = [...(existing.samples || []), descriptor];
    if (samples.length > MAX_SAMPLES_PER_FACE) {
      samples.shift();
    }
    const updated = {
      ...existing,
      samples,
      thumbnail: newThumbnail || existing.thumbnail,
      updatedAt: Date.now()
    };
    return this._putRecord(updated);
  }

  async renameFace(id, newName, newNote) {
    const existing = this.faces.find((f) => f.id === id);
    if (!existing) return null;
    const updated = {
      ...existing,
      name: newName.trim() || existing.name,
      note: newNote !== undefined ? newNote.trim() : existing.note,
      updatedAt: Date.now()
    };
    return this._putRecord(updated);
  }

  async deleteFace(id) {
    if (this.db) {
      await new Promise((resolve, reject) => {
        const tx = this.db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      await this.reload();
    } else {
      this.faces = this.faces.filter((f) => f.id !== id);
      this._rebuildCentroids();
      localStorage.setItem('biolens_faces_fallback', JSON.stringify(this.faces));
    }
  }

  /**
   * Match a live face descriptor against all locally stored profiles
   * using centroid + top-k sample ensemble scoring.
   */
  recognize(liveDescriptor) {
    if (!liveDescriptor || this.faces.length === 0) {
      return { matched: false, face: null, score: 0 };
    }

    let bestFace = null;
    let bestScore = 0;

    for (const face of this.faces) {
      const samples = face.samples || [];
      if (samples.length === 0) continue;

      const scores = samples.map((s) => compareHybrid(liveDescriptor, s)).sort((a, b) => b - a);
      const centroid = this.centroids.get(face.id);
      let combined = scores[0];
      if (centroid && scores.length >= 2) {
        const cScore = compareHybrid(liveDescriptor, centroid);
        combined = scores[0] * 0.55 + cScore * 0.45;
      } else if (scores.length >= 2) {
        combined = scores[0] * 0.70 + scores[1] * 0.30;
      }

      if (combined > bestScore) {
        bestScore = combined;
        bestFace = face;
      }
    }

    const matched = bestFace !== null && bestScore >= this.threshold;
    return {
      matched,
      face: matched ? bestFace : null,
      bestCandidate: bestFace,
      score: Math.round(bestScore)
    };
  }

  exportJson() {
    return JSON.stringify(
      {
        app: 'BioLens',
        version: 2,
        exportedAt: new Date().toISOString(),
        faces: this.faces
      },
      null,
      2
    );
  }

  async importJson(jsonText) {
    const parsed = JSON.parse(jsonText);
    const list = Array.isArray(parsed) ? parsed : parsed.faces;
    if (!Array.isArray(list)) throw new Error('ไฟล์ JSON ไม่ถูกต้อง');

    let importedCount = 0;
    for (const item of list) {
      if (!item || !item.name || !Array.isArray(item.samples) || item.samples.length === 0) continue;
      const record = {
        id: item.id || `face_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        name: String(item.name).slice(0, 60),
        note: String(item.note || '').slice(0, 100),
        thumbnail: item.thumbnail || '',
        faceShape: item.faceShape || '',
        samples: item.samples.slice(-MAX_SAMPLES_PER_FACE),
        createdAt: item.createdAt || Date.now(),
        updatedAt: Date.now()
      };
      await this._putRecord(record);
      importedCount++;
    }
    return importedCount;
  }
}
