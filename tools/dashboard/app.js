import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ---- Global State ----
const state = {
  episodes: [],
  currentEp: null,
  meta: null,
  frames: [],
  truthFrames: [],
  events: [],
  candidates: [],
  frameIdx: 0,
  playing: false,
  speed: 1.0,
  lastPlayTs: 0,
  camModes: { wrist: 'rgb', left: 'rgb', right: 'rgb' },
  layers: {
    truth: true,
    belief: true,
    points: true,
    cameras: true,
    table: true,
    candidates: true,
  },
  showNoise: false,
  selectedCandBatch: -1, // -1 = auto (nearest to current frame)
};

// ---- Three.js Scene Manager ----
class SceneViewer {
  constructor(container) {
    this.container = container;
    this.meshCache = new Map();
    this.geomMeshes = new Map();
    this.geomMeta = new Map();

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1120);

    // Coordinate note: MuJoCo is Z-up. Set camera.up = (0,0,1) so orbit feels natural!
    const w = container.clientWidth || 900;
    const h = container.clientHeight || 490;
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.02, 15.0);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(1.48, -0.78, 0.78);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0.56, 0.0, 0.08);
    this.controls.update();

    // Studio-style dark lighting
    this.scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.85));
    const key = new THREE.DirectionalLight(0xffffff, 1.35);
    key.position.set(1.6, -1.2, 2.2);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x93c5fd, 0.65);
    fill.position.set(-1.2, 1.4, 1.4);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0xc4b5fd, 0.45);
    rim.position.set(0.2, 1.6, 0.6);
    this.scene.add(rim);

    // Subtle world floor grid below table
    const grid = new THREE.GridHelper(3.0, 30, 0x334155, 0x1e293b);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(0.55, 0.0, -0.76);
    this.scene.add(grid);

    // Layer groups
    this.robotGroup = new THREE.Group();
    this.truthPartsGroup = new THREE.Group();
    this.beliefGroup = new THREE.Group();
    this.pointsGroup = new THREE.Group();
    this.camerasGroup = new THREE.Group();
    this.tablePlaneGroup = new THREE.Group();
    this.candidatesGroup = new THREE.Group();

    this.scene.add(
      this.robotGroup,
      this.truthPartsGroup,
      this.beliefGroup,
      this.pointsGroup,
      this.camerasGroup,
      this.tablePlaneGroup,
      this.candidatesGroup
    );

    // Reusable unit sphere geometry for 1-sigma ellipsoids
    this.unitSphereGeo = new THREE.SphereGeometry(1, 20, 14);

    // Resize observer
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(container);

    const animate = () => {
      requestAnimationFrame(animate);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    animate();
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w > 10 && h > 10) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    }
  }

  setPreset(name) {
    if (name === 'orbit') {
      this.camera.position.set(1.48, -0.78, 0.78);
      this.controls.target.set(0.56, 0.0, 0.08);
    } else if (name === 'top') {
      this.camera.position.set(0.58, -0.02, 1.25);
      this.controls.target.set(0.58, 0.0, 0.02);
    } else if (name === 'side') {
      this.camera.position.set(0.58, -1.25, 0.34);
      this.controls.target.set(0.58, 0.0, 0.14);
    } else if (name === 'close') {
      this.camera.position.set(1.02, -0.48, 0.42);
      this.controls.target.set(0.62, -0.10, 0.04);
    }
    this.controls.update();
  }

  async loadMeshGeometry(meshKey) {
    if (this.meshCache.has(meshKey)) return this.meshCache.get(meshKey);
    const p = (async () => {
      try {
        const res = await fetch(`/meshes/${meshKey}.bin`);
        if (!res.ok) return null;
        const buf = await res.arrayBuffer();
        const header = new Uint32Array(buf, 0, 2);
        const nvert = header[0];
        const nface = header[1];
        const verts = new Float32Array(buf, 8, nvert * 3);
        const faces = new Uint32Array(buf, 8 + nvert * 12, nface * 3);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
        geo.setIndex(new THREE.BufferAttribute(faces, 1));
        geo.computeVertexNormals();
        return geo;
      } catch {
        return null;
      }
    })();
    this.meshCache.set(meshKey, p);
    return p;
  }

  clearGroup(grp) {
    while (grp.children.length > 0) {
      const child = grp.children.pop();
      grp.remove(child);
    }
  }

  async initEpisodeGeoms(geomsStatic) {
    this.clearGroup(this.robotGroup);
    this.clearGroup(this.truthPartsGroup);
    this.geomMeshes.clear();
    this.geomMeta.clear();

    const tasks = (geomsStatic || []).map(async (g) => {
      let geo = null;
      if (g.type === 7 && g.mesh) {
        geo = await this.loadMeshGeometry(g.mesh);
      }
      if (!geo) {
        if (g.type === 6) {
          geo = new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
        } else if (g.type === 5) {
          // MuJoCo cylinder is Z-aligned, Three.js CylinderGeometry is Y-aligned
          geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 24);
          geo.rotateX(Math.PI / 2);
        } else if (g.type === 2) {
          geo = new THREE.SphereGeometry(g.size[0], 18, 12);
        } else {
          geo = new THREE.BoxGeometry(0.03, 0.03, 0.03);
        }
      }
      let [r, gr, b, a] = g.rgba || [0.6, 0.65, 0.72, 1.0];
      if (g.category === 'table' && g.name === 'table') {
        r = 0.16; gr = 0.21; b = 0.29;
      }
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(r, gr, b),
        roughness: g.category === 'truth_part' ? 0.30 : g.category === 'table' ? 0.92 : 0.45,
        metalness: g.category === 'truth_part' ? 0.60 : g.category === 'robot' ? 0.25 : 0.08,
        transparent: a < 0.99,
        opacity: a,
      });
      const mesh = new THREE.Mesh(geo, mat);
      this.geomMeshes.set(String(g.gid), mesh);
      this.geomMeta.set(String(g.gid), g);
      if (g.category === 'truth_part') {
        this.truthPartsGroup.add(mesh);
      } else {
        this.robotGroup.add(mesh);
      }
    });
    await Promise.all(tasks);
  }

  async updateFrame(frame, truthFrame, layers, candBatch) {
    if (!frame) return;

    // 1. Update MuJoCo geoms (robot, gripper, fixture, table, truth parts)
    this.truthPartsGroup.visible = !!layers.truth;
    const geoms = frame.geoms || {};
    for (const [gid, pose] of Object.entries(geoms)) {
      const mesh = this.geomMeshes.get(gid);
      if (!mesh) continue;
      mesh.position.set(pose[0], pose[1], pose[2]);
      mesh.quaternion.set(pose[3], pose[4], pose[5], pose[6]);
    }

    // 2. Belief CAD + 1-sigma ellipsoids
    this.clearGroup(this.beliefGroup);
    this.beliefGroup.visible = !!layers.belief;
    if (layers.belief && frame.belief) {
      for (const obj of frame.belief) {
        const isFixture = obj.id === 'fixture';
        const ex = Number(obj.existence ?? 1.0);
        if (!isFixture && !state.showNoise && ex < 0.05) continue;
        const col = isFixture
          ? 0x22d3ee
          : ex >= 0.7 ? 0x22c55e : ex >= 0.3 ? 0xf59e0b : 0xf43f5e;
        const cadKey = isFixture ? 'cad__fixture' : `cad__${obj.type_id}`;
        let geo = await this.loadMeshGeometry(cadKey);
        if (!geo) geo = new THREE.BoxGeometry(0.04, 0.04, 0.02);
        const mat = new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: 0.24,
          transparent: true,
          opacity: isFixture ? 0.18 : Math.max(0.28, Math.min(0.72, 0.25 + 0.45 * ex)),
          depthWrite: false,
          roughness: 0.3,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(obj.pos_world[0], obj.pos_world[1], obj.pos_world[2]);
        mesh.quaternion.set(obj.quat_xyzw[0], obj.quat_xyzw[1], obj.quat_xyzw[2], obj.quat_xyzw[3]);
        this.beliefGroup.add(mesh);

        // 1-sigma position ellipsoid from cov_6x6[:3, :3]
        if (!isFixture && obj.cov_6x6 && obj.cov_6x6.length >= 3) {
          const cov3 = [
            [obj.cov_6x6[0][0], obj.cov_6x6[0][1], obj.cov_6x6[0][2]],
            [obj.cov_6x6[1][0], obj.cov_6x6[1][1], obj.cov_6x6[1][2]],
            [obj.cov_6x6[2][0], obj.cov_6x6[2][1], obj.cov_6x6[2][2]],
          ];
          const { vals, vecs } = jacobiEigen3x3(cov3);
          const radii = vals.map((v) => Math.max(0.0025, Math.min(0.22, Math.sqrt(Math.max(0, v)))));
          const ellMat = new THREE.MeshBasicMaterial({
            color: col,
            wireframe: true,
            transparent: true,
            opacity: 0.34,
          });
          const ell = new THREE.Mesh(this.unitSphereGeo, ellMat);
          ell.position.set(obj.pos_world[0], obj.pos_world[1], obj.pos_world[2]);
          const R = new THREE.Matrix4().set(
            vecs[0][0], vecs[0][1], vecs[0][2], 0,
            vecs[1][0], vecs[1][1], vecs[1][2], 0,
            vecs[2][0], vecs[2][1], vecs[2][2], 0,
            0, 0, 0, 1
          );
          ell.quaternion.setFromRotationMatrix(R);
          ell.scale.set(radii[0], radii[1], radii[2]);
          this.beliefGroup.add(ell);
        }
      }
    }

    // 3. Reconstructed 3D points
    this.clearGroup(this.pointsGroup);
    this.pointsGroup.visible = !!layers.points;
    if (layers.points && frame.points_3d && frame.points_3d.length > 0) {
      const n = frame.points_3d.length;
      const posArr = new Float32Array(n * 3);
      const colArr = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const pt = frame.points_3d[i];
        posArr[3 * i] = pt[0];
        posArr[3 * i + 1] = pt[1];
        posArr[3 * i + 2] = pt[2];
        colArr[3 * i] = pt[3];
        colArr[3 * i + 1] = pt[4];
        colArr[3 * i + 2] = pt[5];
      }
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
      pGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
      const pMat = new THREE.PointsMaterial({ size: 0.011, vertexColors: true, transparent: true, opacity: 0.92 });
      this.pointsGroup.add(new THREE.Points(pGeo, pMat));
    }

    // 4. Camera frustums: Estimated (indigo) vs True (emerald)
    this.clearGroup(this.camerasGroup);
    this.camerasGroup.visible = !!layers.cameras;
    if (layers.cameras) {
      const estCams = frame.cameras_est || {};
      const trueCams = (truthFrame && truthFrame.cameras_true) || {};
      for (const v of ['left', 'right', 'wrist']) {
        if (estCams[v]) {
          this.camerasGroup.add(buildFrustum(estCams[v], v === 'wrist' ? 0xa5b4fc : 0x6366f1, 0.12));
        }
        if (trueCams[v] && v !== 'wrist') {
          this.camerasGroup.add(buildFrustum(trueCams[v], 0x34d399, 0.12));
          if (estCams[v]) {
            const lGeo = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(...estCams[v].pos),
              new THREE.Vector3(...trueCams[v].pos),
            ]);
            this.camerasGroup.add(new THREE.Line(lGeo, new THREE.LineBasicMaterial({ color: 0xf43f5e })));
          }
        }
      }
    }

    // 5. Estimated table plane
    this.clearGroup(this.tablePlaneGroup);
    this.tablePlaneGroup.visible = !!layers.table;
    if (layers.table && frame.table_est && frame.table_est.normal) {
      const n = new THREE.Vector3(...frame.table_est.normal).normalize();
      const d = Number(frame.table_est.offset_world || 0);
      const cx = 0.62, cy = 0.036;
      const cz = -(n.x * cx + n.y * cy + d) / (Math.abs(n.z) > 1e-6 ? n.z : 1);
      const planeGeo = new THREE.PlaneGeometry(1.1, 0.9, 10, 8);
      const planeMat = new THREE.MeshBasicMaterial({
        color: 0x818cf8,
        wireframe: true,
        transparent: true,
        opacity: 0.32,
      });
      const planeMesh = new THREE.Mesh(planeGeo, planeMat);
      planeMesh.position.set(cx, cy, cz + 0.001);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
      planeMesh.quaternion.copy(q);
      this.tablePlaneGroup.add(planeMesh);
    }

    // 6. Grasp candidates ghost grippers (shown when selected explicitly, or within ±3.5s of selection time)
    this.clearGroup(this.candidatesGroup);
    const showCandsNow = !!layers.candidates && candBatch && candBatch.candidates
      && (state.selectedCandBatch >= 0 || Math.abs(frame.t - candBatch.t) <= 3.5);
    this.candidatesGroup.visible = showCandsNow;
    if (showCandsNow) {
      for (const c of candBatch.candidates) {
        const col = candidateColor(c);
        this.candidatesGroup.add(buildGhostGripper(c, col, !!c.chosen));
      }
    }
  }
}

function candidateColor(c) {
  if (c.chosen) return 0x22c55e; // bright emerald
  if (c.rejected_by === 'mujoco_penetration') return 0xef4444; // red
  if (c.rejected_by === 'swept_clearance') return 0xf97316; // orange
  if (c.rejected_by === 'chance_tool_clearance') return 0xeab308; // yellow
  if (c.rejected_by === 'ik_limits') return 0xa855f7; // purple
  if (c.rejected_by === 'excluded_yaw') return 0x64748b; // slate
  if (c.tray_ok === false) return 0x06b6d4; // cyan (feasible pick, tray_ok=False)
  return 0x60a5fa; // blue (feasible runner-up)
}

function buildGhostGripper(c, hexColor, isChosen) {
  const grp = new THREE.Group();
  grp.position.set(c.pinch_pos[0], c.pinch_pos[1], c.pinch_pos[2]);
  grp.quaternion.set(c.quat_xyzw[0], c.quat_xyzw[1], c.quat_xyzw[2], c.quat_xyzw[3]);

  const opacity = isChosen ? 0.85 : 0.42;
  const mat = new THREE.MeshStandardMaterial({
    color: hexColor,
    emissive: hexColor,
    emissiveIntensity: isChosen ? 0.35 : 0.15,
    transparent: true,
    opacity,
    depthWrite: false,
  });

  // Two parallel finger pads at +-X around pinch
  const padGeo = new THREE.BoxGeometry(0.008, 0.027, 0.044);
  const padL = new THREE.Mesh(padGeo, mat);
  padL.position.set(-0.028, 0, -0.014);
  const padR = new THREE.Mesh(padGeo, mat);
  padR.position.set(0.028, 0, -0.014);
  // Crossbar + gripper palm stem along -Z
  const bar = new THREE.Mesh(new THREE.BoxGeometry(0.064, 0.018, 0.016), mat);
  bar.position.set(0, 0, -0.045);
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.11, 12), mat);
  stem.rotation.x = Math.PI / 2;
  stem.position.set(0, 0, -0.108);

  // Highlighted wrist-camera sphere at CAMERA_CENTER_LOCAL = [0.014, +0.110, -0.214]
  const camColor = c.camera_table_side ? 0xf43f5e : 0x38bdf8;
  const camMat = new THREE.MeshStandardMaterial({
    color: camColor,
    emissive: camColor,
    emissiveIntensity: isChosen ? 0.5 : 0.2,
    transparent: true,
    opacity: isChosen ? 0.88 : 0.45,
    depthWrite: false,
  });
  const camSphere = new THREE.Mesh(new THREE.SphereGeometry(0.026, 14, 10), camMat);
  camSphere.position.set(0.014, 0.110, -0.214);

  // Arm from stem to camera sphere
  const linkGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, -0.15),
    new THREE.Vector3(0.014, 0.110, -0.214),
  ]);
  const linkLine = new THREE.Line(linkGeo, new THREE.LineBasicMaterial({ color: camColor, transparent: true, opacity }));

  grp.add(padL, padR, bar, stem, camSphere, linkLine);
  return grp;
}

function buildFrustum(camObj, hexColor, depth = 0.12) {
  // OpenCV camera frame: +Z forward, +X right, +Y down
  const w = depth * 0.56;
  const h = depth * 0.34;
  const pts = [
    [0, 0, 0], [-w, -h, depth],
    [0, 0, 0], [w, -h, depth],
    [0, 0, 0], [w, h, depth],
    [0, 0, 0], [-w, h, depth],
    [-w, -h, depth], [w, -h, depth],
    [w, -h, depth], [w, h, depth],
    [w, h, depth], [-w, h, depth],
    [-w, h, depth], [-w, -h, depth],
  ].map((p) => new THREE.Vector3(...p));
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: hexColor, transparent: true, opacity: 0.9 }));
  lines.position.set(camObj.pos[0], camObj.pos[1], camObj.pos[2]);
  lines.quaternion.set(camObj.quat_xyzw[0], camObj.quat_xyzw[1], camObj.quat_xyzw[2], camObj.quat_xyzw[3]);
  return lines;
}

function jacobiEigen3x3(A) {
  const M = [
    [A[0][0], A[0][1], A[0][2]],
    [A[1][0], A[1][1], A[1][2]],
    [A[2][0], A[2][1], A[2][2]],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let iter = 0; iter < 15; iter++) {
    let p = 0, q = 1, maxv = Math.abs(M[0][1]);
    if (Math.abs(M[0][2]) > maxv) { p = 0; q = 2; maxv = Math.abs(M[0][2]); }
    if (Math.abs(M[1][2]) > maxv) { p = 1; q = 2; maxv = Math.abs(M[1][2]); }
    if (maxv < 1e-12) break;
    const diff = M[q][q] - M[p][p];
    const t = Math.abs(M[p][q]) < 1e-20 ? 0 : (diff === 0 ? 1 : (Math.sign(diff) / (Math.abs(diff) / (2 * M[p][q]) + Math.sqrt(1 + (diff / (2 * M[p][q])) ** 2))));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
    const app = M[p][p], aqq = M[q][q], apq = M[p][q];
    M[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    M[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    M[p][q] = M[q][p] = 0;
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = M[r][p], arq = M[r][q];
        M[r][p] = M[p][r] = c * arp - s * arq;
        M[r][q] = M[q][r] = s * arp + c * arq;
      }
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }
  return { vals: [M[0][0], M[1][1], M[2][2]], vecs: V };
}

function quatAngleDeg(q1, q2) {
  const dot = Math.abs(q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]);
  const clamped = Math.min(1.0, Math.max(-1.0, dot));
  return (2 * Math.acos(clamped) * 180) / Math.PI;
}

function symmetryOriErrDeg(qBelief, qTruth, typeId) {
  const q1 = new THREE.Quaternion(qBelief[0], qBelief[1], qBelief[2], qBelief[3]);
  const q2 = new THREE.Quaternion(qTruth[0], qTruth[1], qTruth[2], qTruth[3]);
  const rel = q1.clone().invert().multiply(q2);
  const R = new THREE.Matrix4().makeRotationFromQuaternion(rel);
  const e = R.elements; // column-major
  // Extract axis alignment for bolts (+X axis, C6) / nuts (+Z axis, D6) / washers (+Z axis, O(2))
  if (typeId && typeId.startsWith('nut')) {
    let best = 180;
    for (const flip of [0, Math.PI]) {
      for (let k = 0; k < 6; k++) {
        const ang = (k * Math.PI) / 3;
        const qS = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), ang);
        if (flip > 0) qS.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI));
        const d = quatAngleDeg([rel.x, rel.y, rel.z, rel.w], [qS.x, qS.y, qS.z, qS.w]);
        if (d < best) best = d;
      }
    }
    return best;
  }
  if (typeId && typeId.startsWith('bolt')) {
    let best = 180;
    for (let k = 0; k < 6; k++) {
      const ang = (k * Math.PI) / 3;
      const qS = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), ang);
      const d = quatAngleDeg([rel.x, rel.y, rel.z, rel.w], [qS.x, qS.y, qS.z, qS.w]);
      if (d < best) best = d;
    }
    return best;
  }
  if (typeId && typeId.startsWith('washer')) {
    // O(2) symmetry about Z axis with flip: error is angle between Z axes modulo sign
    const zDot = Math.min(1.0, Math.abs(e[10]));
    return (Math.acos(zDot) * 180) / Math.PI;
  }
  return quatAngleDeg(qBelief, qTruth);
}

function dist3(a, b) {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

// ---- UI Rendering ----
const viewer = new SceneViewer(document.getElementById('viewport3d'));

async function loadEpisodeList() {
  const res = await fetch('/api/episodes');
  const data = await res.json();
  state.episodes = data.episodes || [];
  const nFail = state.episodes.filter((e) => !e.success || e.false_accept).length;
  document.getElementById('sidebarSubtitle').textContent = `${state.episodes.length} episodes · ${nFail} failed`;
  renderSidebar();

  const urlParams = new URLSearchParams(window.location.search);
  const reqEp = urlParams.get('episode');
  const initial = (reqEp && state.episodes.find((e) => e.episode_id === reqEp || e.dir === reqEp)) || state.episodes[0];
  if (initial) {
    await selectEpisode(initial.dir);
  }
}

function renderSidebar() {
  const container = document.getElementById('episodeList');
  const query = document.getElementById('epSearch').value.trim().toLowerCase();
  const failedOnly = document.getElementById('failedOnlyToggle').checked;

  const filtered = state.episodes.filter((e) => {
    if (failedOnly && e.success && !e.false_accept) return false;
    if (query && !`${e.task_id} ${e.seed} ${e.failure || ''}`.toLowerCase().includes(query)) return false;
    return true;
  });

  container.innerHTML = '';
  for (const ep of filtered) {
    const btn = document.createElement('button');
    btn.className = 'ep-item' + (state.currentEp === ep.dir ? ' active' : '');
    const physChip = ep.success
      ? '<span class="chip chip-green">PASS</span>'
      : '<span class="chip chip-red">FAIL</span>';
    const faChip = ep.false_accept ? '<span class="chip chip-amber">FALSE ACCEPT</span>' : '';
    const frChip = ep.false_reject ? '<span class="chip chip-muted">sym fail</span>' : '';
    btn.innerHTML = `
      <div class="ep-top">
        <span class="ep-name" title="${ep.task_id}">${ep.task_id}</span>
        <span class="ep-seed">#${ep.seed}</span>
      </div>
      <div class="ep-chips">${physChip}${faChip}${frChip}</div>
      <div class="ep-fail">${ep.failure ? ep.failure : (ep.seconds != null ? `${ep.seconds}s · ${ep.n_frames} frames` : '')}</div>
    `;
    btn.addEventListener('click', () => selectEpisode(ep.dir));
    container.appendChild(btn);
  }
  if (!filtered.length) {
    container.innerHTML = '<div style="padding:16px;color:var(--text-dim);font-size:12px;">No matching episodes.</div>';
  }
}

async function selectEpisode(epDir) {
  state.playing = false;
  updatePlayButton();
  state.currentEp = epDir;
  renderSidebar();

  const [meta, frames, truthFrames, events, candidates] = await Promise.all([
    fetch(`/episodes/${epDir}/meta.json`).then((r) => r.json()),
    fetch(`/episodes/${epDir}/frames.json`).then((r) => r.json()),
    fetch(`/episodes/${epDir}/truth.json`).then((r) => r.json()).catch(() => []),
    fetch(`/episodes/${epDir}/events.json`).then((r) => r.json()).catch(() => []),
    fetch(`/episodes/${epDir}/candidates.json`).then((r) => r.json()).catch(() => []),
  ]);

  state.meta = meta;
  state.frames = frames || [];
  state.truthFrames = truthFrames || [];
  state.events = events || [];
  state.candidates = candidates || [];
  state.frameIdx = 0;
  state.selectedCandBatch = -1;

  // Populate static status cards
  document.getElementById('taskTitle').textContent = meta.task_id || epDir;
  document.getElementById('seedChip').textContent = `seed ${meta.seed}`;
  document.getElementById('taskInstruction').textContent = meta.instruction || meta.description || '—';
  document.getElementById('durationValue').textContent = meta.seconds != null ? `${meta.seconds} s` : '—';
  document.getElementById('framesValue').textContent = `${state.frames.length}`;
  document.getElementById('commitValue').textContent = meta.commit_sha || '—';

  const chips = [];
  chips.push(meta.success
    ? '<span class="chip chip-green">Physics: SUCCESS</span>'
    : '<span class="chip chip-red">Physics: FAIL</span>');
  chips.push(meta.symbolic_success
    ? '<span class="chip chip-green">Believed: SUCCESS</span>'
    : '<span class="chip chip-muted">Believed: FAIL</span>');
  if (meta.false_accept) {
    chips.push('<span class="chip chip-amber">⚠ FALSE ACCEPT</span>');
  }
  document.getElementById('outcomeChips').innerHTML = chips.join('');

  const failBox = document.getElementById('failureReasonBox');
  failBox.textContent = meta.failure || 'Completed cleanly';
  failBox.className = 'failure-box' + (meta.failure ? ' is-fail' : '');

  // Calibration metrics
  const cal = meta.camera_localization || {};
  const lc = cal.cameras && cal.cameras.left;
  const rc = cal.cameras && cal.cameras.right;
  const pl = cal.plane;
  document.getElementById('leftCamErr').textContent = lc ? `${lc.translation_error_mm.toFixed(1)} mm · ${lc.rotation_error_deg.toFixed(2)}°` : '—';
  document.getElementById('rightCamErr').textContent = rc ? `${rc.translation_error_mm.toFixed(1)} mm · ${rc.rotation_error_deg.toFixed(2)}°` : '—';
  document.getElementById('tableErr').textContent = pl ? `${pl.height_error_mm.toFixed(1)} mm · ${pl.tilt_error_deg.toFixed(2)}°` : '—';

  // Candidate batch dropdown
  const batchSel = document.getElementById('candBatchSelect');
  batchSel.innerHTML = '<option value="-1">Auto (nearest to t)</option>';
  state.candidates.forEach((b, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `#${idx + 1} t=${b.t.toFixed(1)}s ${b.primitive} (${b.candidates.length})`;
    batchSel.appendChild(opt);
  });

  // Timeline slider & markers
  const slider = document.getElementById('frameSlider');
  slider.max = String(Math.max(0, state.frames.length - 1));
  slider.value = '0';
  renderTimelineMarkers();

  await viewer.initEpisodeGeoms(meta.geoms_static);
  await renderCurrentFrame();
}

function findFrameIndexForTime(t) {
  if (!state.frames.length) return 0;
  let best = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < state.frames.length; i++) {
    const d = Math.abs(state.frames[i].t - t);
    if (d < bestDiff) {
      bestDiff = d;
      best = i;
    }
  }
  return best;
}

function renderTimelineMarkers() {
  const track = document.getElementById('markerTrack');
  const strip = document.getElementById('eventStrip');
  track.innerHTML = '';
  strip.innerHTML = '';
  if (!state.frames.length) return;
  const tMin = state.frames[0].t;
  const tMax = Math.max(tMin + 0.01, state.frames[state.frames.length - 1].t);

  // Deduplicate dense identical-timestamp stage markers slightly while keeping all grasp/release/failure
  const notable = state.events.filter((e) => e.kind !== 'stage' || e.summary.startsWith('enter ') || e.primitive === 'localize_cameras');
  const shown = notable.length ? notable : state.events;

  shown.forEach((ev, idx) => {
    const frac = Math.min(1, Math.max(0, (ev.t - tMin) / (tMax - tMin)));
    const dot = document.createElement('div');
    dot.className = `tl-marker kind-${ev.kind}`;
    dot.style.left = `${frac * 100}%`;
    dot.title = `[${ev.t.toFixed(2)}s] ${ev.summary}`;
    dot.addEventListener('click', () => {
      state.frameIdx = findFrameIndexForTime(ev.t);
      document.getElementById('frameSlider').value = String(state.frameIdx);
      renderCurrentFrame();
    });
    track.appendChild(dot);

    const pill = document.createElement('button');
    pill.className = 'event-pill';
    pill.dataset.evIdx = String(idx);
    const dotColor = ev.kind === 'failure' ? '#ef4444' : ev.kind === 'grasp' ? '#22c55e' : ev.kind === 'release' ? '#06b6d4' : '#818cf8';
    pill.innerHTML = `<i class="dot" style="background:${dotColor}"></i><span class="ev-t">${ev.t.toFixed(1)}s</span><span>${ev.summary}</span>`;
    pill.addEventListener('click', () => {
      state.frameIdx = findFrameIndexForTime(ev.t);
      document.getElementById('frameSlider').value = String(state.frameIdx);
      renderCurrentFrame();
    });
    strip.appendChild(pill);
  });
}

function getActiveCandidateBatch(tNow) {
  if (!state.candidates.length) return null;
  if (state.selectedCandBatch >= 0 && state.selectedCandBatch < state.candidates.length) {
    return state.candidates[state.selectedCandBatch];
  }
  // Pick the latest candidate batch at or before tNow + 1.5s, else the first batch
  let chosen = state.candidates[0];
  for (const b of state.candidates) {
    if (b.t <= tNow + 1.5) chosen = b;
  }
  return chosen;
}

async function renderCurrentFrame() {
  const frame = state.frames[state.frameIdx];
  const truthFrame = state.truthFrames[state.frameIdx] || null;
  if (!frame) return;

  const kPad = String(frame.k).padStart(4, '0');
  document.getElementById('stageValue').textContent = frame.stage || '—';
  document.getElementById('gripperValue').textContent = `meas ${frame.gripper_meas.toFixed(2)} / cmd ${frame.gripper_cmd.toFixed(2)}`;
  document.getElementById('timeValue').textContent = `${frame.t.toFixed(2)} s`;
  document.getElementById('frameCounter').textContent = `${state.frameIdx + 1} / ${state.frames.length} · ${frame.t.toFixed(2)}s`;

  // Update three camera images
  for (const v of ['wrist', 'left', 'right']) {
    const mode = state.camModes[v];
    const img = document.getElementById(`img-${v}`);
    img.src = `/episodes/${state.currentEp}/frames/f${kPad}_${v}_${mode}.jpg`;
  }

  // Update error table
  renderErrorTable(frame, truthFrame);

  // Update grasp candidates table + 3D ghost grippers
  const batch = getActiveCandidateBatch(frame.t);
  renderCandidatesTable(batch);

  // Update 3D viewport
  await viewer.updateFrame(frame, truthFrame, state.layers, batch);
}

function renderErrorTable(frame, truthFrame) {
  const tbody = document.getElementById('errorTableBody');
  tbody.innerHTML = '';

  const belief = frame.belief || [];
  const truth = (truthFrame && truthFrame.objects) || [];
  const matchedTruth = new Set();
  const rows = [];

  for (const b of belief) {
    if (b.id !== 'fixture' && !state.showNoise && Number(b.existence ?? 0) < 0.05) continue;
    let bestT = null;
    let bestDist = Infinity;
    for (const tr of truth) {
      if ((b.id === 'fixture') !== (tr.id === 'fixture')) continue;
      const d = dist3(b.pos_world, tr.pos_world);
      if (d < bestDist) {
        bestDist = d;
        bestT = tr;
      }
    }
    const isMatch = bestT && (b.id === 'fixture' || bestDist <= 0.12);
    if (isMatch) matchedTruth.add(bestT.id);

    const posErrMm = bestT ? bestDist * 1000.0 : null;
    const oriErrDeg = bestT ? symmetryOriErrDeg(b.quat_xyzw, bestT.quat_xyzw, b.type_id) : null;
    const sdPosMm = b.sd_mm ? Math.sqrt((b.sd_mm[0] ** 2 + b.sd_mm[1] ** 2 + b.sd_mm[2] ** 2) / 3.0) : 0;
    const sdOriDeg = b.sd_deg ? Math.sqrt((b.sd_deg[0] ** 2 + b.sd_deg[1] ** 2 + b.sd_deg[2] ** 2) / 3.0) : 0;

    let status = 'OK';
    let rowClass = '';
    if (b.id !== 'fixture') {
      if (!isMatch && b.existence >= 0.35) {
        status = 'PHANTOM';
        rowClass = 'row-danger';
      } else if (isMatch && b.existence >= 0.4 && posErrMm != null && (posErrMm > Math.max(15, 3 * sdPosMm))) {
        status = 'CONFIDENTLY WRONG';
        rowClass = 'row-danger';
      } else if (isMatch && b.existence >= 0.4 && oriErrDeg != null && oriErrDeg > Math.max(25, 3 * sdOriDeg)) {
        status = 'ORI MISMATCH';
        rowClass = 'row-warn';
      } else if (b.existence < 0.35) {
        status = 'LOW EXIST';
        rowClass = 'row-warn';
      }
    }

    rows.push({
      rowClass,
      bid: b.id,
      tid: isMatch ? bestT.id : (bestT ? `~${bestT.id} (${posErrMm.toFixed(0)}mm)` : 'none'),
      cls: b.type_id,
      support: b.support || (b.id === 'fixture' ? 'static' : '—'),
      exist: b.existence.toFixed(2),
      posErr: posErrMm != null ? `${posErrMm.toFixed(1)} mm` : '—',
      sdPos: `${sdPosMm.toFixed(1)} mm`,
      oriErr: oriErrDeg != null ? `${oriErrDeg.toFixed(1)}°` : '—',
      sdOri: `${sdOriDeg.toFixed(1)}°`,
      status,
    });
  }

  // Also list truth objects completely missing from belief!
  for (const tr of truth) {
    if (matchedTruth.has(tr.id)) continue;
    rows.push({
      rowClass: 'row-danger',
      bid: '— (missed)',
      tid: tr.id,
      cls: tr.type_id,
      support: 'truth',
      exist: '0.00',
      posErr: 'MISSING',
      sdPos: '—',
      oriErr: '—',
      sdOri: '—',
      status: 'MISSING FROM BELIEF',
    });
  }

  for (const r of rows) {
    const tr = document.createElement('tr');
    if (r.rowClass) tr.className = r.rowClass;
    const chipCls = r.rowClass === 'row-danger' ? 'chip-red' : r.rowClass === 'row-warn' ? 'chip-amber' : 'chip-green';
    tr.innerHTML = `
      <td class="mono">${r.bid}</td>
      <td class="mono">${r.tid}</td>
      <td class="mono">${r.cls}</td>
      <td>${r.support}</td>
      <td class="mono">${r.exist}</td>
      <td class="mono">${r.posErr}</td>
      <td class="mono">${r.sdPos}</td>
      <td class="mono">${r.oriErr}</td>
      <td class="mono">${r.sdOri}</td>
      <td><span class="chip ${chipCls}">${r.status}</span></td>
    `;
    tbody.appendChild(tr);
  }
}

function renderCandidatesTable(batch) {
  const tbody = document.getElementById('candidatesTableBody');
  const title = document.getElementById('candidatesTitle');
  tbody.innerHTML = '';
  if (!batch) {
    title.textContent = 'Grasp Candidates';
    tbody.innerHTML = '<tr><td colspan="7" style="color:var(--text-dim);padding:14px;">No grasp candidate evaluations logged for this episode.</td></tr>';
    return;
  }
  title.textContent = `Grasp Candidates · ${batch.primitive} (t=${batch.t.toFixed(1)}s)`;
  for (const c of batch.candidates) {
    const tr = document.createElement('tr');
    if (c.chosen) tr.className = 'row-chosen';
    else if (c.rejected_by) tr.className = 'row-danger';
    else if (c.tray_ok === false) tr.className = 'row-warn';

    const rejLabel = c.chosen
      ? '<span class="chip chip-green">CHOSEN</span>'
      : c.rejected_by
        ? `<span class="chip chip-red">${c.rejected_by}</span>`
        : '<span class="chip chip-muted">feasible</span>';
    const camSide = c.camera_table_side
      ? '<span class="chip chip-amber">TABLE SIDE</span>'
      : '<span class="chip chip-accent">UP / CLEAR</span>';
    const marginStr = c.margin_m != null ? `${(c.margin_m * 1000).toFixed(1)} mm` : '—';
    const trayStr = c.tray_ok === null || c.tray_ok === undefined ? '—' : (c.tray_ok ? 'OK' : 'FAIL');
    const rankStr = c.rank_tuple ? `[${c.rank_tuple.slice(0, 5).map((v) => Number(v).toFixed(1)).join(', ')}]` : '—';

    tr.innerHTML = `
      <td class="mono">${c.yaw_deg.toFixed(1)}° / ${c.pitch_deg.toFixed(0)}°</td>
      <td class="mono">${(c.cam_minus_tcp_z_m * 1000).toFixed(1)} mm</td>
      <td>${camSide}</td>
      <td>${rejLabel}</td>
      <td class="mono">${marginStr}</td>
      <td class="mono">${trayStr}</td>
      <td class="mono">${rankStr}</td>
    `;
    tbody.appendChild(tr);
  }
}

function updatePlayButton() {
  document.getElementById('btnPlay').textContent = state.playing ? '❚❚ Pause' : '▶ Play';
}

function playbackLoop(ts) {
  if (state.playing && state.frames.length > 1) {
    const intervalMs = 500 / state.speed; // 2 Hz perception cadence scaled by speed
    if (ts - state.lastPlayTs >= intervalMs) {
      state.lastPlayTs = ts;
      state.frameIdx = (state.frameIdx + 1) % state.frames.length;
      document.getElementById('frameSlider').value = String(state.frameIdx);
      renderCurrentFrame();
    }
  }
  requestAnimationFrame(playbackLoop);
}
requestAnimationFrame(playbackLoop);

// ---- Event Listeners ----
document.getElementById('epSearch').addEventListener('input', renderSidebar);
document.getElementById('failedOnlyToggle').addEventListener('change', renderSidebar);
document.getElementById('showNoiseToggle').addEventListener('change', (e) => {
  state.showNoise = e.target.checked;
  renderCurrentFrame();
});

document.getElementById('frameSlider').addEventListener('input', (e) => {
  state.frameIdx = Number(e.target.value);
  renderCurrentFrame();
});

document.getElementById('btnPlay').addEventListener('click', () => {
  state.playing = !state.playing;
  state.lastPlayTs = performance.now();
  updatePlayButton();
});

document.getElementById('btnPrev').addEventListener('click', () => {
  if (!state.frames.length) return;
  state.frameIdx = Math.max(0, state.frameIdx - 1);
  document.getElementById('frameSlider').value = String(state.frameIdx);
  renderCurrentFrame();
});

document.getElementById('btnNext').addEventListener('click', () => {
  if (!state.frames.length) return;
  state.frameIdx = Math.min(state.frames.length - 1, state.frameIdx + 1);
  document.getElementById('frameSlider').value = String(state.frameIdx);
  renderCurrentFrame();
});

document.getElementById('speedSelect').addEventListener('change', (e) => {
  state.speed = Number(e.target.value);
});

document.getElementById('candBatchSelect').addEventListener('change', (e) => {
  state.selectedCandBatch = Number(e.target.value);
  renderCurrentFrame();
});

document.querySelectorAll('.cam-mode-select').forEach((sel) => {
  sel.addEventListener('change', (e) => {
    const v = e.target.dataset.view;
    state.camModes[v] = e.target.value;
    renderCurrentFrame();
  });
});

document.querySelectorAll('.sync-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode;
    for (const v of ['wrist', 'left', 'right']) {
      state.camModes[v] = mode;
      const sel = document.querySelector(`.cam-mode-select[data-view="${v}"]`);
      if (sel) sel.value = mode;
    }
    renderCurrentFrame();
  });
});

document.querySelectorAll('.layer-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.layer;
    state.layers[key] = !state.layers[key];
    btn.classList.toggle('active', state.layers[key]);
    renderCurrentFrame();
  });
});

document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => viewer.setPreset(btn.dataset.preset));
});

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    state.playing = !state.playing;
    state.lastPlayTs = performance.now();
    updatePlayButton();
  } else if (e.code === 'ArrowLeft') {
    document.getElementById('btnPrev').click();
  } else if (e.code === 'ArrowRight') {
    document.getElementById('btnNext').click();
  }
});

// Expose debug handle for automated Playwright verification
window.__dashboard = { state, viewer, selectEpisode, renderCurrentFrame };

loadEpisodeList();
