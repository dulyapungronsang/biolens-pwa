/**
 * BioLens Geometry & Anthropometric Measurement Engine
 * Computes real-time facial proportions, face shape, head pose,
 * body posture/joint angles, and hand biomechanics.
 */

export const FACE_OVAL = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
];

export const LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
export const RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];
export const LEFT_EYEBROW = [70, 63, 105, 66, 107];
export const RIGHT_EYEBROW = [336, 296, 334, 293, 300];
export const OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
export const INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];
export const NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 2];
export const NOSE_BASE = [129, 98, 2, 327, 358];

export const POSE_TORSO_CONNECTIONS = [
  [11, 12], [11, 23], [12, 24], [23, 24]
];

export const POSE_ARM_CONNECTIONS = [
  [11, 13], [13, 15], [12, 14], [14, 16],
  [15, 17], [15, 19], [16, 18], [16, 20]
];

export const POSE_LEG_CONNECTIONS = [
  [23, 25], [25, 27], [24, 26], [26, 28],
  [27, 29], [29, 31], [28, 30], [30, 32]
];

export const POSE_CONNECTIONS = [
  ...POSE_TORSO_CONNECTIONS,
  ...POSE_ARM_CONNECTIONS,
  ...POSE_LEG_CONNECTIONS
];

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

export function dist2D(a, b, w = 1, h = 1) {
  const dx = (a.x - b.x) * w;
  const dy = (a.y - b.y) * h;
  return Math.hypot(dx, dy);
}

export function dist3D(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function midpoint(a, b) {
  return {
    x: (a.x + b.x) * 0.5,
    y: (a.y + b.y) * 0.5,
    z: ((a.z || 0) + (b.z || 0)) * 0.5
  };
}

/**
 * Interior angle at point B formed by A-B-C in degrees (0..180)
 */
export function angleDeg2D(a, b, c, w = 1, h = 1) {
  const v1x = (a.x - b.x) * w;
  const v1y = (a.y - b.y) * h;
  const v2x = (c.x - b.x) * w;
  const v2y = (c.y - b.y) * h;
  const m1 = Math.hypot(v1x, v1y);
  const m2 = Math.hypot(v2x, v2y);
  if (m1 < 1e-6 || m2 < 1e-6) return 0;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (m1 * m2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

export function angleDeg3D(a, b, c) {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = (a.z || 0) - (b.z || 0);
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = (c.z || 0) - (b.z || 0);
  const m1 = Math.hypot(v1x, v1y, v1z);
  const m2 = Math.hypot(v2x, v2y, v2z);
  if (m1 < 1e-6 || m2 < 1e-6) return 0;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y + v1z * v2z) / (m1 * m2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

export function lineTiltDeg(a, b, w = 1, h = 1) {
  const dx = (b.x - a.x) * w;
  const dy = (b.y - a.y) * h;
  return (Math.atan2(dy, dx) * 180) / Math.PI;
}

/**
 * Extract Euler angles (pitch, yaw, roll in degrees) from MediaPipe 4x4 matrix
 */
function extractHeadPose(matrixData, lm, w, h) {
  if (matrixData && matrixData.length === 16) {
    // Column-major 4x4 matrix
    const m00 = matrixData[0];
    const m10 = matrixData[1];
    const m20 = matrixData[2];
    const m21 = matrixData[6];
    const m22 = matrixData[10];
    const sy = Math.sqrt(m00 * m00 + m10 * m10);
    let pitch, yaw, roll;
    if (sy > 1e-6) {
      pitch = Math.atan2(m21, m22);
      yaw = Math.atan2(-m20, sy);
      roll = Math.atan2(m10, m00);
    } else {
      pitch = Math.atan2(-matrixData[9], matrixData[5]);
      yaw = Math.atan2(-m20, sy);
      roll = 0;
    }
    return {
      pitch: (pitch * 180) / Math.PI,
      yaw: (yaw * 180) / Math.PI,
      roll: (roll * 180) / Math.PI
    };
  }

  // Fallback geometric approximation
  const leftEye = lm[33];
  const rightEye = lm[263];
  const nose = lm[1];
  const roll = lineTiltDeg(leftEye, rightEye, w, h);
  const eyeMid = midpoint(leftEye, rightEye);
  const eyeDist = Math.max(dist2D(leftEye, rightEye, w, h), 1);
  const yaw = (((nose.x - eyeMid.x) * w) / eyeDist) * 75;
  const pitch = (((nose.y - eyeMid.y) * h) / eyeDist - 0.42) * 70;
  return { pitch, yaw, roll };
}

/**
 * Classify facial shape from normalized anthropometric ratios
 */
function classifyFaceShape(faceLength, cheekWidth, foreheadWidth, jawWidth) {
  const lenToCheek = faceLength / Math.max(cheekWidth, 1);
  const jawToCheek = jawWidth / Math.max(cheekWidth, 1);
  const foreheadToCheek = foreheadWidth / Math.max(cheekWidth, 1);
  const foreheadToJaw = foreheadWidth / Math.max(jawWidth, 1);

  if (lenToCheek >= 1.50) {
    return { code: 'oblong', label: 'หน้ายาว (Oblong)', detail: 'ความยาวเด่นกว่าความกว้างชัดเจน' };
  }
  if (foreheadToJaw >= 1.17 && jawToCheek < 0.78) {
    return { code: 'heart', label: 'รูปหัวใจ (Heart)', detail: 'หน้าผากกว้าง ปลายคางเรียวแหลม' };
  }
  if (jawToCheek < 0.78 && foreheadToCheek < 0.85) {
    return { code: 'diamond', label: 'รูปเพชร (Diamond)', detail: 'โหนกแก้มเด่น หน้าผากและกรามแคบกว่า' };
  }
  if (lenToCheek <= 1.24) {
    if (jawToCheek >= 0.84) {
      return { code: 'square', label: 'หน้าเหลี่ยม (Square)', detail: 'แนวกรามและหน้าผากกว้างใกล้เคียงกัน' };
    }
    return { code: 'round', label: 'หน้ากลม (Round)', detail: 'ความกว้างและความยาวสมดุล มุมกรามโค้งมน' };
  }
  if (jawToCheek >= 0.86 && Math.abs(foreheadToJaw - 1) < 0.1) {
    return { code: 'square', label: 'หน้าเหลี่ยม (Square)', detail: 'กรอบหน้าช่วงกรามชัดและสมดุล' };
  }
  return { code: 'oval', label: 'รูปไข่ (Oval)', detail: 'สัดส่วนสมดุล โหนกแก้มกว้างกว่ากรามเล็กน้อย' };
}

/**
 * Compute comprehensive anthropometric measurements for a single detected face
 */
export function analyzeFace(landmarks, imgW, imgH, matrixData = null) {
  const lm = landmarks;
  const p = (idx) => lm[idx];

  // Key facial points
  const topForehead = p(10);
  const chin = p(152);
  const glabella = p(9);
  const noseBase = p(2);
  const noseTip = p(1);
  const noseLeft = p(129);
  const noseRight = p(358);
  const cheekL = p(234);
  const cheekR = p(454);
  const foreheadL = p(54);
  const foreheadR = p(284);
  const jawL = p(172);
  const jawR = p(397);

  // Eyes & Irises
  const lEyeOuter = p(33), lEyeInner = p(133), lEyeTop = p(159), lEyeBot = p(145);
  const rEyeInner = p(362), rEyeOuter = p(263), rEyeTop = p(386), rEyeBot = p(374);
  const lIris = lm[468] || midpoint(lEyeOuter, lEyeInner);
  const rIris = lm[473] || midpoint(rEyeInner, rEyeOuter);

  // Eyebrows
  const lBrowArch = p(105), rBrowArch = p(334);

  // Mouth
  const mouthL = p(61), mouthR = p(291);
  const lipUpperTop = p(0), lipUpperBot = p(13);
  const lipLowerTop = p(14), lipLowerBot = p(17);

  // MediaPipe landmark #10 sits mid-forehead; extrapolate anatomical hairline (trichion) along chin->#10 axis
  const estHairline = {
    x: topForehead.x + (topForehead.x - chin.x) * 0.17,
    y: topForehead.y + (topForehead.y - chin.y) * 0.17,
    z: (topForehead.z || 0) + ((topForehead.z || 0) - (chin.z || 0)) * 0.17
  };

  // Distances in source pixel space
  const faceLength = dist2D(estHairline, chin, imgW, imgH);
  const cheekWidth = dist2D(cheekL, cheekR, imgW, imgH);
  const foreheadWidth = dist2D(foreheadL, foreheadR, imgW, imgH);
  const jawWidth = dist2D(jawL, jawR, imgW, imgH);
  const ipd = dist2D(lIris, rIris, imgW, imgH);

  const lEyeW = dist2D(lEyeOuter, lEyeInner, imgW, imgH);
  const rEyeW = dist2D(rEyeInner, rEyeOuter, imgW, imgH);
  const lEyeH = dist2D(lEyeTop, lEyeBot, imgW, imgH);
  const rEyeH = dist2D(rEyeTop, rEyeBot, imgW, imgH);
  const lEAR = lEyeH / Math.max(lEyeW, 1);
  const rEAR = rEyeH / Math.max(rEyeW, 1);

  const lBrowGap = dist2D(lBrowArch, lEyeTop, imgW, imgH);
  const rBrowGap = dist2D(rBrowArch, rEyeTop, imgW, imgH);

  const noseLength = dist2D(glabella, noseBase, imgW, imgH);
  const noseWidth = dist2D(noseLeft, noseRight, imgW, imgH);

  const mouthWidth = dist2D(mouthL, mouthR, imgW, imgH);
  const mouthOpen = dist2D(lipUpperBot, lipLowerTop, imgW, imgH);
  const lipThickness = dist2D(lipUpperTop, lipLowerBot, imgW, imgH);

  // Facial Thirds (Trichion -> Glabella -> Subnasale -> Menton)
  const upperThird = dist2D(estHairline, glabella, imgW, imgH);
  const midThird = dist2D(glabella, noseBase, imgW, imgH);
  const lowerThird = dist2D(noseBase, chin, imgW, imgH);
  const thirdTotal = Math.max(upperThird + midThird + lowerThird, 1);
  const thirds = {
    upperPct: (upperThird / thirdTotal) * 100,
    midPct: (midThird / thirdTotal) * 100,
    lowerPct: (lowerThird / thirdTotal) * 100
  };

  // Ratios & Golden Ratio (1.618 ideal aesthetic reference)
  const lengthWidthRatio = faceLength / Math.max(cheekWidth, 1);
  const goldenDev = Math.abs(lengthWidthRatio - 1.618) / 1.618;
  const goldenScore = Math.max(0, Math.min(100, (1 - goldenDev * 1.15) * 100));

  // Left-right bilateral symmetry around midline (10 -> 152)
  const midX = (topForehead.x + chin.x + noseTip.x) / 3;
  const symPairs = [
    [cheekL, cheekR],
    [jawL, jawR],
    [lEyeOuter, rEyeOuter],
    [mouthL, mouthR],
    [lBrowArch, rBrowArch]
  ];
  let symErrSum = 0;
  for (const [a, b] of symPairs) {
    const dl = Math.abs(a.x - midX) * imgW;
    const dr = Math.abs(b.x - midX) * imgW;
    const avg = Math.max((dl + dr) * 0.5, 1);
    const dy = Math.abs(a.y - b.y) * imgH;
    symErrSum += (Math.abs(dl - dr) + dy * 0.5) / avg;
  }
  const symmetryPct = Math.max(0, Math.min(100, (1 - symErrSum / symPairs.length) * 100));

  const faceShape = classifyFaceShape(faceLength, cheekWidth, foreheadWidth, jawWidth);
  const headPose = extractHeadPose(matrixData, lm, imgW, imgH);

  // Bounding box (normalized 0..1)
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const idx of FACE_OVAL) {
    const pt = lm[idx];
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }

  return {
    landmarks: lm,
    bbox: { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY },
    faceLength,
    cheekWidth,
    foreheadWidth,
    jawWidth,
    lengthWidthRatio,
    goldenScore,
    symmetryPct,
    thirds,
    faceShape,
    ipd,
    lEyeW,
    rEyeW,
    lEAR,
    rEAR,
    lBrowGap,
    rBrowGap,
    noseLength,
    noseWidth,
    mouthWidth,
    mouthOpen,
    lipThickness,
    headPose,
    anchors: {
      topForehead, chin, glabella, noseBase, noseTip,
      cheekL, cheekR, foreheadL, foreheadR, jawL, jawR,
      lIris, rIris, lBrowArch, rBrowArch, lEyeTop, rEyeTop,
      mouthL, mouthR, lipUpperTop, lipLowerBot
    }
  };
}

/**
 * Analyze full-body 33-landmark pose
 */
export function analyzePose(landmarks, imgW, imgH) {
  const lm = landmarks;
  const vis = (i) => (lm[i]?.visibility ?? 1) > 0.42;

  const lSh = lm[11], rSh = lm[12];
  const lEl = lm[13], rEl = lm[14];
  const lWr = lm[15], rWr = lm[16];
  const lHp = lm[23], rHp = lm[24];
  const lKn = lm[25], rKn = lm[26];
  const lAn = lm[27], rAn = lm[28];

  const hasShoulders = vis(11) && vis(12);
  const hasHips = vis(23) && vis(24);

  const shoulderWidth = hasShoulders ? dist2D(lSh, rSh, imgW, imgH) : null;
  // Normalize tilt relative to horizontal (-90..90)
  const rawShTilt = hasShoulders ? lineTiltDeg(rSh, lSh, imgW, imgH) : null;
  const shoulderTilt = rawShTilt !== null
    ? (((rawShTilt + 90) % 180 + 180) % 180) - 90
    : null;

  const hipWidth = hasHips ? dist2D(lHp, rHp, imgW, imgH) : null;
  const rawHpTilt = hasHips ? lineTiltDeg(rHp, lHp, imgW, imgH) : null;
  const hipTilt = rawHpTilt !== null
    ? (((rawHpTilt + 90) % 180 + 180) % 180) - 90
    : null;

  const shoulderHipRatio = shoulderWidth && hipWidth ? shoulderWidth / Math.max(hipWidth, 1) : null;

  let spineTilt = null;
  let shMid = null;
  let hpMid = null;
  if (hasShoulders && hasHips) {
    shMid = midpoint(lSh, rSh);
    hpMid = midpoint(lHp, rHp);
    const dx = (shMid.x - hpMid.x) * imgW;
    const dy = (hpMid.y - shMid.y) * imgH;
    spineTilt = (Math.atan2(dx, Math.max(dy, 1)) * 180) / Math.PI;
  }

  const angles = {
    leftElbow: vis(11) && vis(13) && vis(15) ? angleDeg2D(lSh, lEl, lWr, imgW, imgH) : null,
    rightElbow: vis(12) && vis(14) && vis(16) ? angleDeg2D(rSh, rEl, rWr, imgW, imgH) : null,
    leftShoulder: vis(23) && vis(11) && vis(13) ? angleDeg2D(lHp, lSh, lEl, imgW, imgH) : null,
    rightShoulder: vis(24) && vis(12) && vis(14) ? angleDeg2D(rHp, rSh, rEl, imgW, imgH) : null,
    leftHip: vis(11) && vis(23) && vis(25) ? angleDeg2D(lSh, lHp, lKn, imgW, imgH) : null,
    rightHip: vis(12) && vis(24) && vis(26) ? angleDeg2D(rSh, rHp, rKn, imgW, imgH) : null,
    leftKnee: vis(23) && vis(25) && vis(27) ? angleDeg2D(lHp, lKn, lAn, imgW, imgH) : null,
    rightKnee: vis(24) && vis(26) && vis(28) ? angleDeg2D(rHp, rKn, rAn, imgW, imgH) : null
  };

  // Detailed Body Segment Lengths (Torso, Arms, Legs)
  const leftUpperArm = vis(11) && vis(13) ? dist2D(lSh, lEl, imgW, imgH) : null;
  const rightUpperArm = vis(12) && vis(14) ? dist2D(rSh, rEl, imgW, imgH) : null;
  const leftForearm = vis(13) && vis(15) ? dist2D(lEl, lWr, imgW, imgH) : null;
  const rightForearm = vis(14) && vis(16) ? dist2D(rEl, rWr, imgW, imgH) : null;
  const leftArmTotal = leftUpperArm && leftForearm ? leftUpperArm + leftForearm : null;
  const rightArmTotal = rightUpperArm && rightForearm ? rightUpperArm + rightForearm : null;

  const leftThigh = vis(23) && vis(25) ? dist2D(lHp, lKn, imgW, imgH) : null;
  const rightThigh = vis(24) && vis(26) ? dist2D(rHp, rKn, imgW, imgH) : null;
  const leftShin = vis(25) && vis(27) ? dist2D(lKn, lAn, imgW, imgH) : null;
  const rightShin = vis(26) && vis(28) ? dist2D(rKn, rAn, imgW, imgH) : null;
  const leftLegTotal = leftThigh && leftShin ? leftThigh + leftShin : null;
  const rightLegTotal = rightThigh && rightShin ? rightThigh + rightShin : null;

  const torsoLength = shMid && hpMid ? dist2D(shMid, hpMid, imgW, imgH) : null;
  const stanceWidth = vis(27) && vis(28) ? dist2D(lAn, rAn, imgW, imgH) : null;

  const segments = {
    head: vis(0),
    torso: hasShoulders && hasHips,
    leftArm: vis(11) && vis(13) && vis(15),
    rightArm: vis(12) && vis(14) && vis(16),
    leftLeg: vis(23) && vis(25) && vis(27),
    rightLeg: vis(24) && vis(26) && vis(28)
  };

  let postureLabel = 'สมดุลดี';
  if (shoulderTilt !== null && Math.abs(shoulderTilt) > 4.5) {
    postureLabel = shoulderTilt > 0 ? 'ไหล่เอียงซ้าย' : 'ไหล่เอียงขวา';
  } else if (spineTilt !== null && Math.abs(spineTilt) > 6) {
    postureLabel = 'แกนลำตัวเอียง';
  }

  return {
    landmarks: lm,
    shoulderWidth,
    shoulderTilt,
    hipWidth,
    hipTilt,
    shoulderHipRatio,
    spineTilt,
    torsoLength,
    stanceWidth,
    arms: {
      leftUpperArm, rightUpperArm, leftForearm, rightForearm, leftArmTotal, rightArmTotal
    },
    legs: {
      leftThigh, rightThigh, leftShin, rightShin, leftLegTotal, rightLegTotal
    },
    segments,
    shMid,
    hpMid,
    angles,
    postureLabel
  };
}

/**
 * Analyze a single 21-landmark hand
 */
export function analyzeHand(landmarks, handednessLabel, imgW, imgH) {
  const lm = landmarks;
  const wrist = lm[0];

  const palmWidth = dist2D(lm[5], lm[17], imgW, imgH);
  const handLength = dist2D(lm[0], lm[12], imgW, imgH);
  const pinchDist = dist2D(lm[4], lm[8], imgW, imgH);
  const thumbPinkySpan = dist2D(lm[4], lm[20], imgW, imgH);
  const pinchRatio = pinchDist / Math.max(palmWidth, 1);

  const fingers = [
    { name: 'โป้ง', angle: angleDeg3D(lm[1], lm[2], lm[4]), tip: 4, pip: 3, mcp: 2 },
    { name: 'ชี้', angle: angleDeg3D(lm[5], lm[6], lm[8]), tip: 8, pip: 6, mcp: 5 },
    { name: 'กลาง', angle: angleDeg3D(lm[9], lm[10], lm[12]), tip: 12, pip: 10, mcp: 9 },
    { name: 'นาง', angle: angleDeg3D(lm[13], lm[14], lm[16]), tip: 16, pip: 14, mcp: 13 },
    { name: 'ก้อย', angle: angleDeg3D(lm[17], lm[18], lm[20]), tip: 20, pip: 18, mcp: 17 }
  ];

  // Determine extended fingers using distance from wrist & joint angle
  const extended = fingers.map((f, idx) => {
    if (idx === 0) {
      const tipToPinkyMcp = dist3D(lm[4], lm[17]);
      const ipToPinkyMcp = dist3D(lm[3], lm[17]);
      return tipToPinkyMcp > ipToPinkyMcp * 1.08 && f.angle > 142;
    }
    const tipToWrist = dist3D(lm[f.tip], wrist);
    const pipToWrist = dist3D(lm[f.pip], wrist);
    return tipToWrist > pipToWrist * 1.08 && f.angle > 145;
  });

  const extendedCount = extended.filter(Boolean).length;

  let gesture = `${extendedCount} นิ้ว`;
  if (pinchRatio < 0.34 && extended[2] && extended[3]) {
    gesture = 'โอเค / จีบนิ้ว';
  } else if (extendedCount === 5) {
    gesture = 'แบมือ (Open)';
  } else if (extendedCount === 0) {
    gesture = 'กำหมัด (Fist)';
  } else if (extended[1] && extended[2] && !extended[3] && !extended[4]) {
    gesture = 'ชู 2 นิ้ว (Peace)';
  } else if (extended[0] && !extended[1] && !extended[2] && !extended[3] && !extended[4]) {
    gesture = 'กดไลก์ (Thumb)';
  } else if (!extended[0] && extended[1] && !extended[2] && !extended[3] && !extended[4]) {
    gesture = 'นิ้วชี้ (Point)';
  }

  const labelTh = handednessLabel === 'Left' ? 'มือซ้าย' : handednessLabel === 'Right' ? 'มือขวา' : 'มือ';

  return {
    landmarks: lm,
    handedness: handednessLabel,
    labelTh,
    palmWidth,
    handLength,
    pinchDist,
    pinchRatio,
    thumbPinkySpan,
    fingers: fingers.map((f, i) => ({ ...f, extended: extended[i] })),
    extendedCount,
    gesture
  };
}
