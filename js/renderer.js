/**
 * BioLens Precision Canvas Overlay Renderer
 * Draws crisp technical caliper lines, face contours, eye/brow/mouth vectors,
 * body posture alignment & joint angle arcs, hand skeletons, and face recognition tags.
 */

import {
  FACE_OVAL,
  LEFT_EYE,
  RIGHT_EYE,
  LEFT_EYEBROW,
  RIGHT_EYEBROW,
  OUTER_LIPS,
  INNER_LIPS,
  NOSE_BRIDGE,
  NOSE_BASE,
  POSE_TORSO_CONNECTIONS,
  POSE_ARM_CONNECTIONS,
  POSE_LEG_CONNECTIONS,
  HAND_CONNECTIONS
} from './geometry.js';

/**
 * Compute normalized (0..1) -> canvas pixel mapping accounting for object-fit (cover/contain) and mirror
 */
export function createProjector(canvasW, canvasH, srcW, srcH, fit = 'cover', mirrored = false) {
  const safeSrcW = Math.max(srcW || 1, 1);
  const safeSrcH = Math.max(srcH || 1, 1);
  const scale =
    fit === 'contain'
      ? Math.min(canvasW / safeSrcW, canvasH / safeSrcH)
      : Math.max(canvasW / safeSrcW, canvasH / safeSrcH);
  const drawW = safeSrcW * scale;
  const drawH = safeSrcH * scale;
  const offsetX = (canvasW - drawW) * 0.5;
  const offsetY = (canvasH - drawH) * 0.5;

  return {
    scale,
    drawW,
    drawH,
    offsetX,
    offsetY,
    pt(lm) {
      const nx = mirrored ? 1 - lm.x : lm.x;
      return {
        x: offsetX + nx * drawW,
        y: offsetY + lm.y * drawH
      };
    }
  };
}

function drawPolyline(ctx, landmarks, indices, proj, closed = false) {
  if (!indices.length) return;
  ctx.beginPath();
  for (let i = 0; i < indices.length; i++) {
    const p = proj.pt(landmarks[indices[i]]);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  if (closed) ctx.closePath();
  ctx.stroke();
}

function drawPillLabel(ctx, text, x, y, bg = 'rgba(12, 16, 22, 0.84)', fg = '#f3f5f8', border = null, fontSize = 11) {
  ctx.save();
  ctx.font = `600 ${fontSize}px "JetBrains Mono", "IBM Plex Sans Thai", sans-serif`;
  const metrics = ctx.measureText(text);
  const padX = 7;
  const h = fontSize + 8;
  const w = metrics.width + padX * 2;
  const rx = Math.round(x - w * 0.5);
  const ry = Math.round(y - h * 0.5);

  ctx.beginPath();
  ctx.roundRect(rx, ry, w, h, 5);
  ctx.fillStyle = bg;
  ctx.fill();
  if (border) {
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  ctx.fillStyle = fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y + 0.5);
  ctx.restore();
}

/**
 * Draw a technical measurement caliper line with perpendicular end ticks and optional label
 */
function drawCaliperLine(ctx, p1, p2, color, label = '', dashed = false, tickLen = 5, labelOffsetY = 0) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  if (dashed) ctx.setLineDash([4, 4]);

  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.stroke();

  // Perpendicular end ticks
  ctx.setLineDash([]);
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy);
  if (len > 4) {
    const nx = (-dy / len) * tickLen;
    const ny = (dx / len) * tickLen;
    ctx.beginPath();
    ctx.moveTo(p1.x - nx, p1.y - ny);
    ctx.lineTo(p1.x + nx, p1.y + ny);
    ctx.moveTo(p2.x - nx, p2.y - ny);
    ctx.lineTo(p2.x + nx, p2.y + ny);
    ctx.stroke();
  }

  if (label && len > 26) {
    const mx = (p1.x + p2.x) * 0.5;
    const my = (p1.y + p2.y) * 0.5 + labelOffsetY;
    drawPillLabel(ctx, label, mx, my, 'rgba(11, 14, 19, 0.85)', color, 'rgba(255,255,255,0.14)', 10.5);
  }
  ctx.restore();
}

/**
 * Draw corner bracket reticle around a detected face with recognition identity tag
 */
function drawFaceRecognitionFrame(ctx, face, recognition, proj) {
  const tl = proj.pt({ x: face.bbox.minX, y: face.bbox.minY });
  const br = proj.pt({ x: face.bbox.maxX, y: face.bbox.maxY });
  const left = Math.min(tl.x, br.x) - 14;
  const right = Math.max(tl.x, br.x) + 14;
  const top = Math.min(tl.y, br.y) - 20;
  const bottom = Math.max(tl.y, br.y) + 14;
  const corner = Math.max(14, Math.min(26, (right - left) * 0.14));

  const isMatched = recognition?.matched;
  const isNewAlert = !isMatched && recognition?.isNewAlerting;
  const accent = isMatched ? '#22c55e' : isNewAlert ? '#f59e0b' : '#22d3ee';

  ctx.save();
  ctx.strokeStyle = accent;
  ctx.lineWidth = isNewAlert ? 2.4 : 2;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(left, top + corner); ctx.lineTo(left, top); ctx.lineTo(left + corner, top);
  // Top-right
  ctx.moveTo(right - corner, top); ctx.lineTo(right, top); ctx.lineTo(right, top + corner);
  // Bottom-left
  ctx.moveTo(left, bottom - corner); ctx.lineTo(left, bottom); ctx.lineTo(left + corner, bottom);
  // Bottom-right
  ctx.moveTo(right - corner, bottom); ctx.lineTo(right, bottom); ctx.lineTo(right, bottom - corner);
  ctx.stroke();

  // Name & Shape Tag above frame
  const shapeShort = face.faceShape.label.split(' ')[0];
  const nameText = isMatched
    ? `${recognition.face.name}  •  ${recognition.score}%`
    : isNewAlert
      ? `พบใบหน้าใหม่  •  ${shapeShort}`
      : `กำลังตรวจจับ  •  ${shapeShort}`;
  const cx = (left + right) * 0.5;
  drawPillLabel(
    ctx,
    nameText,
    cx,
    Math.max(22, top - 14),
    isMatched
      ? 'rgba(13, 38, 24, 0.92)'
      : isNewAlert
        ? 'rgba(42, 26, 8, 0.92)'
        : 'rgba(12, 18, 26, 0.88)',
    isMatched ? '#86efac' : isNewAlert ? '#fde68a' : '#cffafe',
    accent,
    12
  );
  ctx.restore();
}

function drawFaceOverlay(ctx, face, recognition, proj, layers) {
  const lm = face.landmarks;
  const a = face.anchors;

  // Optional dense mesh points
  if (layers.mesh) {
    ctx.save();
    ctx.fillStyle = 'rgba(34, 211, 238, 0.35)';
    for (let i = 0; i < lm.length; i += 2) {
      const p = proj.pt(lm[i]);
      ctx.fillRect(p.x - 0.8, p.y - 0.8, 1.6, 1.6);
    }
    ctx.restore();
  }

  // Primary anatomical contours (face oval, eyes, brows, nose, lips)
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Face contour
  ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
  ctx.lineWidth = 1.6;
  drawPolyline(ctx, lm, FACE_OVAL, proj, true);

  // Eyes
  ctx.strokeStyle = '#67e8f9';
  ctx.lineWidth = 1.4;
  drawPolyline(ctx, lm, LEFT_EYE, proj, true);
  drawPolyline(ctx, lm, RIGHT_EYE, proj, true);

  // Iris centers
  const lIrisP = proj.pt(a.lIris);
  const rIrisP = proj.pt(a.rIris);
  ctx.fillStyle = '#22d3ee';
  for (const ip of [lIrisP, rIrisP]) {
    ctx.beginPath();
    ctx.arc(ip.x, ip.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.85)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Eyebrows
  ctx.strokeStyle = '#a5f3fc';
  ctx.lineWidth = 1.7;
  drawPolyline(ctx, lm, LEFT_EYEBROW, proj, false);
  drawPolyline(ctx, lm, RIGHT_EYEBROW, proj, false);

  // Nose
  ctx.strokeStyle = 'rgba(186, 230, 253, 0.72)';
  ctx.lineWidth = 1.3;
  drawPolyline(ctx, lm, NOSE_BRIDGE, proj, false);
  drawPolyline(ctx, lm, NOSE_BASE, proj, false);

  // Lips
  ctx.strokeStyle = '#f472b6';
  ctx.lineWidth = 1.5;
  drawPolyline(ctx, lm, OUTER_LIPS, proj, true);
  ctx.strokeStyle = 'rgba(244, 114, 182, 0.6)';
  ctx.lineWidth = 1;
  drawPolyline(ctx, lm, INNER_LIPS, proj, true);
  ctx.restore();

  // Recognition Frame & Name Tag
  drawFaceRecognitionFrame(ctx, face, recognition, proj);

  // Precision Measurement Caliper Lines
  if (layers.measures) {
    const pTop = proj.pt(a.topForehead);
    const pChin = proj.pt(a.chin);
    const pCheekL = proj.pt(a.cheekL);
    const pCheekR = proj.pt(a.cheekR);
    const pForeheadL = proj.pt(a.foreheadL);
    const pForeheadR = proj.pt(a.foreheadR);
    const pJawL = proj.pt(a.jawL);
    const pJawR = proj.pt(a.jawR);
    const pMouthL = proj.pt(a.mouthL);
    const pMouthR = proj.pt(a.mouthR);
    const pGlab = proj.pt(a.glabella);
    const pNoseB = proj.pt(a.noseBase);

    // Vertical facial midline (Length) — place label cleanly to the side of lower-mid face
    drawCaliperLine(ctx, pTop, pChin, 'rgba(34, 211, 238, 0.72)', '', true, 6);
    drawPillLabel(
      ctx,
      `H ${Math.round(face.faceLength)}`,
      pCheekR.x + 28,
      (pTop.y + pChin.y) * 0.5,
      'rgba(11, 14, 19, 0.86)',
      '#22d3ee',
      'rgba(34, 211, 238, 0.35)',
      10.5
    );

    // Horizontal Facial Thirds tick marks on midline
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 1.2;
    for (const tp of [pGlab, pNoseB]) {
      ctx.beginPath();
      ctx.moveTo(tp.x - 10, tp.y);
      ctx.lineTo(tp.x + 10, tp.y);
      ctx.stroke();
    }
    ctx.restore();

    // Cheekbone width caliper
    drawCaliperLine(ctx, pCheekL, pCheekR, '#38bdf8', `W ${Math.round(face.cheekWidth)}`, false, 6, 16);

    // Forehead & Jaw width dashed calipers
    drawCaliperLine(ctx, pForeheadL, pForeheadR, 'rgba(125, 211, 252, 0.7)', '', true, 4);
    drawCaliperLine(ctx, pJawL, pJawR, 'rgba(125, 211, 252, 0.7)', `กราม ${Math.round(face.jawWidth)}`, true, 4, 14);

    // Inter-pupillary distance (IPD) line
    drawCaliperLine(ctx, lIrisP, rIrisP, '#fde047', `IPD ${Math.round(face.ipd)}`, false, 5, -14);

    // Eyebrow-to-eye gap vectors
    const lBrowP = proj.pt(a.lBrowArch);
    const lEyeTopP = proj.pt(a.lEyeTop);
    const rBrowP = proj.pt(a.rBrowArch);
    const rEyeTopP = proj.pt(a.rEyeTop);
    drawCaliperLine(ctx, lBrowP, lEyeTopP, '#a5f3fc', '', false, 3);
    drawCaliperLine(ctx, rBrowP, rEyeTopP, '#a5f3fc', '', false, 3);

    // Mouth width caliper
    drawCaliperLine(ctx, pMouthL, pMouthR, '#f472b6', '', false, 4);
  }
}

function drawJointAngleArc(ctx, a, b, c, angleVal, proj, color = '#f59e0b') {
  const pa = proj.pt(a);
  const pb = proj.pt(b);
  const pc = proj.pt(c);

  const ang1 = Math.atan2(pa.y - pb.y, pa.x - pb.x);
  const ang2 = Math.atan2(pc.y - pb.y, pc.x - pb.x);
  let diff = ang2 - ang1;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;

  ctx.save();
  ctx.beginPath();
  ctx.arc(pb.x, pb.y, 18, ang1, ang1 + diff, diff < 0);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  const midAng = ang1 + diff * 0.5;
  const lx = pb.x + Math.cos(midAng) * 32;
  const ly = pb.y + Math.sin(midAng) * 32;
  drawPillLabel(ctx, `${Math.round(angleVal)}°`, lx, ly, 'rgba(20, 16, 10, 0.86)', '#fcd34d', 'rgba(245, 158, 11, 0.45)', 10.5);
  ctx.restore();
}

function drawPoseOverlay(ctx, pose, proj, layers) {
  const lm = pose.landmarks;
  const vis = (i) => (lm[i]?.visibility ?? 1) > 0.42;

  const drawSegmentGroup = (pairs, strokeStyle, width = 2.6) => {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = width;
    for (const [i, j] of pairs) {
      if (!vis(i) || !vis(j)) continue;
      const p1 = proj.pt(lm[i]);
      const p2 = proj.pt(lm[j]);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }
  };

  // Segmented Anatomical Skeleton: Torso (Amber), Arms (Sky), Legs (Coral)
  ctx.save();
  ctx.lineCap = 'round';
  drawSegmentGroup(POSE_TORSO_CONNECTIONS, 'rgba(245, 158, 11, 0.85)', 2.8);
  drawSegmentGroup(POSE_ARM_CONNECTIONS, 'rgba(56, 189, 248, 0.88)', 2.5);
  drawSegmentGroup(POSE_LEG_CONNECTIONS, 'rgba(251, 146, 60, 0.90)', 2.7);

  // Key body joint nodes color-coded by region
  const jointStyles = [
    { ids: [11, 12, 23, 24], color: '#fbbf24' }, // Torso
    { ids: [13, 14, 15, 16], color: '#38bdf8' }, // Arms
    { ids: [25, 26, 27, 28], color: '#fb923c' }  // Legs
  ];
  for (const group of jointStyles) {
    for (const idx of group.ids) {
      if (!vis(idx)) continue;
      const p = proj.pt(lm[idx]);
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4.6, 0, Math.PI * 2);
      ctx.fillStyle = group.color;
      ctx.fill();
      ctx.strokeStyle = '#0b0d11';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  ctx.restore();

  if (layers.measures) {
    if (pose.shoulderTilt !== null) {
      const lSh = proj.pt(lm[11]);
      const rSh = proj.pt(lm[12]);
      const sign = pose.shoulderTilt >= 0 ? '+' : '';
      drawCaliperLine(ctx, lSh, rSh, '#fbbf24', `ไหล่ ${sign}${pose.shoulderTilt.toFixed(1)}°`, true, 7, -15);
    }

    if (pose.hipTilt !== null) {
      const lHp = proj.pt(lm[23]);
      const rHp = proj.pt(lm[24]);
      const sign = pose.hipTilt >= 0 ? '+' : '';
      drawCaliperLine(ctx, lHp, rHp, '#f59e0b', `สะโพก ${sign}${pose.hipTilt.toFixed(1)}°`, true, 7, 15);
    }

    if (pose.shMid && pose.hpMid) {
      const pShMid = proj.pt(pose.shMid);
      const pHpMid = proj.pt(pose.hpMid);
      drawCaliperLine(ctx, pShMid, pHpMid, '#fde68a', `แกน ${Math.abs(pose.spineTilt).toFixed(1)}°`, true, 5);
    }

    if (pose.stanceWidth !== null && vis(27) && vis(28)) {
      const lAn = proj.pt(lm[27]);
      const rAn = proj.pt(lm[28]);
      drawCaliperLine(ctx, lAn, rAn, '#fb923c', `ก้าว ${Math.round(pose.stanceWidth)}`, true, 6, 15);
    }

    if (pose.angles.leftElbow !== null) drawJointAngleArc(ctx, lm[11], lm[13], lm[15], pose.angles.leftElbow, proj, '#38bdf8');
    if (pose.angles.rightElbow !== null) drawJointAngleArc(ctx, lm[12], lm[14], lm[16], pose.angles.rightElbow, proj, '#38bdf8');
    if (pose.angles.leftKnee !== null) drawJointAngleArc(ctx, lm[23], lm[25], lm[27], pose.angles.leftKnee, proj, '#fb923c');
    if (pose.angles.rightKnee !== null) drawJointAngleArc(ctx, lm[24], lm[26], lm[28], pose.angles.rightKnee, proj, '#fb923c');
  }
}

function drawHandOverlay(ctx, hand, proj, layers) {
  const lm = hand.landmarks;

  // Hand bones
  ctx.save();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.88)';
  ctx.lineWidth = 2.1;
  ctx.lineCap = 'round';
  for (const [i, j] of HAND_CONNECTIONS) {
    const p1 = proj.pt(lm[i]);
    const p2 = proj.pt(lm[j]);
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }

  // 21 landmarks (fingertips highlighted)
  const tips = new Set([4, 8, 12, 16, 20]);
  for (let i = 0; i < lm.length; i++) {
    const p = proj.pt(lm[i]);
    const isTip = tips.has(i);
    ctx.beginPath();
    ctx.arc(p.x, p.y, isTip ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fillStyle = isTip ? '#6ee7b7' : '#10b981';
    ctx.fill();
    ctx.strokeStyle = '#07140f';
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }
  ctx.restore();

  // Hand gesture pill near wrist
  const pWrist = proj.pt(lm[0]);
  drawPillLabel(
    ctx,
    `${hand.labelTh} • ${hand.gesture}`,
    pWrist.x,
    pWrist.y + 22,
    'rgba(8, 28, 20, 0.88)',
    '#6ee7b7',
    'rgba(52, 211, 153, 0.45)',
    11
  );

  if (layers.measures) {
    // Thumb-Index pinch distance line (label positioned above pinch vector)
    const pThumb = proj.pt(lm[4]);
    const pIndex = proj.pt(lm[8]);
    drawCaliperLine(ctx, pThumb, pIndex, '#34d399', `จีบ ${Math.round(hand.pinchDist)}`, true, 4, -15);

    // Thumb-Pinky full span line (label positioned cleanly below midpoint)
    const pPinky = proj.pt(lm[20]);
    drawCaliperLine(ctx, pThumb, pPinky, 'rgba(110, 231, 183, 0.6)', `กาง ${Math.round(hand.thumbPinkySpan)}`, true, 4, 15);

    // Palm width line
    const pMcp5 = proj.pt(lm[5]);
    const pMcp17 = proj.pt(lm[17]);
    drawCaliperLine(ctx, pMcp5, pMcp17, 'rgba(167, 243, 208, 0.65)', '', false, 4);
  }
}

/**
 * Main render function used by both live viewfinder and snapshot exporter
 */
export function renderOverlay(ctx, canvasW, canvasH, srcW, srcH, state, options = {}) {
  const { fit = 'cover', mirrored = false, layers } = options;
  const proj = createProjector(canvasW, canvasH, srcW, srcH, fit, mirrored);

  if (layers.pose && state.pose) {
    drawPoseOverlay(ctx, state.pose, proj, layers);
  }

  if (layers.face && state.faces && state.faces.length > 0) {
    for (let i = 0; i < state.faces.length; i++) {
      drawFaceOverlay(ctx, state.faces[i], state.recognitions[i], proj, layers);
    }
  }

  if (layers.hands && state.hands && state.hands.length > 0) {
    for (const hand of state.hands) {
      drawHandOverlay(ctx, hand, proj, layers);
    }
  }
}
