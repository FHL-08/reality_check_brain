import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { renderInputsAndRegex, renderPlannerDynamics, updatePlannerActiveTime } from './planner_graph.js';

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ---- Global State ----
const state = {
  episodes: [],
  catalog: [],
  sidebarMode: 'episodes',
  workspaceView: 'replay',
  analysis: null,
  customRegexTrace: null,
  customParseError: null,
  selectedAstarCall: 0,
  plannerRenderedEp: null,
  plannerRenderedCall: -1,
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
  activeTab: 'errors',
  selectedCandBatch: -1,
};

// Exact MuJoCo Robotiq 2F-140 + wrist mount + wrist camera transforms relative to candidate pinch frame
const GRIPPER_CAND_PARTS = [
  { mesh: 'mj__wrist_mount', isCam: true, pos: [-0.00002, 0.03894, -0.25190], quat: [0.52525, -0.52488, 0.47364, 0.47358] },
  { mesh: null, isCam: true, box: [0.0896, 0.0250, 0.0308], pos: [0.00027, 0.11622, -0.21330], quat: [0.19509, 0.0, 0.0, 0.98079] },
  { mesh: 'mj__gripper__base_mount', isCam: false, pos: [-0.00036, 0.00008, -0.23267], quat: [0.70609, 0.00048, 0.70812, -0.00046] },
  { mesh: 'mj__gripper__base', isCam: false, pos: [-0.00002, 0.0, -0.19599], quat: [0.00148, -0.00147, 0.70713, -0.70708] },
  { mesh: 'mj__gripper__driver', isCam: false, pos: [0.04226, -0.00020, -0.17273], quat: [0.52012, 0.52022, -0.47894, -0.47902] },
  { mesh: 'mj__gripper__coupler', isCam: false, pos: [0.07810, -0.00025, -0.13408], quat: [0.97886, 0.00143, -0.20451, 0.00075] },
  { mesh: 'mj__gripper__spring_link', isCam: false, pos: [0.04434, 0.00089, -0.13020], quat: [0.93834, 0.00874, -0.34517, 0.01715] },
  { mesh: 'mj__gripper__follower', isCam: false, pos: [0.08183, -0.00020, -0.08071], quat: [0.69569, 0.69570, 0.12654, 0.12654] },
  { mesh: 'mj__gripper__pad', isCam: false, pos: [0.06755, 0.0, -0.05206], quat: [0.00203, 0.0, 1.0, 0.0] },
  { mesh: 'mj__gripper__driver', isCam: false, pos: [-0.04225, 0.00020, -0.17274], quat: [0.52023, -0.52012, 0.47902, -0.47894] },
  { mesh: 'mj__gripper__coupler', isCam: false, pos: [-0.07810, 0.00025, -0.13408], quat: [-0.00143, 0.97887, 0.00074, 0.20450] },
  { mesh: 'mj__gripper__spring_link', isCam: false, pos: [-0.04404, -0.00088, -0.12995], quat: [-0.00868, 0.93973, 0.01718, 0.34138] },
  { mesh: 'mj__gripper__follower', isCam: false, pos: [-0.08112, 0.00020, -0.08015], quat: [0.69518, -0.69517, -0.12933, 0.12934] },
  { mesh: 'mj__gripper__pad', isCam: false, pos: [-0.06662, 0.0, -0.05162], quat: [0.0, 0.00199, 0.0, 1.0] },
];

// ---- Three.js Scene Manager ----
class SceneViewer {
  constructor(container) {
    this.container = container;
    this.meshCache = new Map();
    this.geomMeshes = new Map();
    this.geomMeta = new Map();
    this.raycaster = new THREE.Raycaster();
    this.pointerDownPos = null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0b0e);

    const w = Math.max(100, container.clientWidth || 800);
    const h = Math.max(100, container.clientHeight || 420);
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.02, 15.0);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(1.46, -0.76, 0.74);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0.56, 0.0, 0.08);
    this.controls.update();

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

    const grid = new THREE.GridHelper(3.0, 30, 0x334155, 0x1e293b);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(0.55, 0.0, -0.76);
    this.scene.add(grid);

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

    this.unitSphereGeo = new THREE.SphereGeometry(1, 18, 12);

    // Click-to-inspect raycasting (ignore drags > 5px)
    this.renderer.domElement.addEventListener('pointerdown', (e) => {
      this.pointerDownPos = { x: e.clientX, y: e.clientY };
    });
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (!this.pointerDownPos) return;
      const dx = e.clientX - this.pointerDownPos.x;
      const dy = e.clientY - this.pointerDownPos.y;
      this.pointerDownPos = null;
      if (Math.hypot(dx, dy) <= 5) {
        this.handleClick(e);
      }
    });

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(container);

    const animate = () => {
      requestAnimationFrame(animate);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    animate();
  }

  handleClick(event) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const targets = [];
    if (this.beliefGroup.visible) targets.push(...this.beliefGroup.children);
    if (this.truthPartsGroup.visible) targets.push(...this.truthPartsGroup.children);
    if (this.candidatesGroup.visible) targets.push(...this.candidatesGroup.children);
    const hits = this.raycaster.intersectObjects(targets, true);
    let pickInfo = null;
    for (const hit of hits) {
      let cur = hit.object;
      while (cur) {
        if (cur.userData && cur.userData.pickInfo) {
          pickInfo = cur.userData.pickInfo;
          break;
        }
        cur = cur.parent;
      }
      if (pickInfo) break;
    }
    showPickTooltip(pickInfo, event.clientX - rect.left, event.clientY - rect.top);
  }

  resize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    if (w > 10 && h > 10) {
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    }
  }

  setPreset(name) {
    if (name === 'orbit') {
      this.camera.position.set(1.46, -0.76, 0.74);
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

    this.truthPartsGroup.visible = !!layers.truth;
    const geoms = frame.geoms || {};
    const truthObjs = (truthFrame && truthFrame.objects) || [];
    for (const [gid, pose] of Object.entries(geoms)) {
      const mesh = this.geomMeshes.get(gid);
      if (!mesh) continue;
      mesh.position.set(pose[0], pose[1], pose[2]);
      mesh.quaternion.set(pose[3], pose[4], pose[5], pose[6]);
      const gmeta = this.geomMeta.get(gid);
      if (gmeta && gmeta.category === 'truth_part') {
        const partName = gmeta.body.replace(/^part_/, '');
        const trObj = truthObjs.find((o) => o.id === partName);
        mesh.userData.pickInfo = {
          kind: 'truth',
          id: partName,
          type_id: trObj ? trObj.type_id : gmeta.body,
          pos_world: pose.slice(0, 3),
          quat_xyzw: pose.slice(3, 7),
        };
      }
    }

    this.clearGroup(this.beliefGroup);
    this.beliefGroup.visible = !!layers.belief;
    if (layers.belief && frame.belief) {
      const boundIds = new Set(
        ((state.analysis && state.analysis.bindings) || [])
          .map((b) => b && b.object_id)
          .filter(Boolean)
      );
      const estCams = frame.cameras_est || {};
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
          emissiveIntensity: 0.22,
          transparent: true,
          opacity: isFixture ? 0.18 : Math.max(0.14, Math.min(0.75, 0.12 + 0.60 * ex)),
          depthWrite: false,
          roughness: 0.3,
        });
        const nearestTruth = findNearestTruth(obj, truthObjs);
        const pickInfo = {
          kind: 'belief',
          obj,
          nearestTruth,
          rayAlign: null,
        };
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(obj.pos_world[0], obj.pos_world[1], obj.pos_world[2]);
        mesh.quaternion.set(obj.quat_xyzw[0], obj.quat_xyzw[1], obj.quat_xyzw[2], obj.quat_xyzw[3]);
        mesh.userData.pickInfo = pickInfo;
        this.beliefGroup.add(mesh);

        if (!isFixture && obj.cov_6x6 && obj.cov_6x6.length >= 3) {
          const cov3 = [
            [obj.cov_6x6[0][0], obj.cov_6x6[0][1], obj.cov_6x6[0][2]],
            [obj.cov_6x6[1][0], obj.cov_6x6[1][1], obj.cov_6x6[1][2]],
            [obj.cov_6x6[2][0], obj.cov_6x6[2][1], obj.cov_6x6[2][2]],
          ];
          const { vals, vecs } = jacobiEigen3x3(cov3);
          const radii = vals.map((v) => Math.max(0.002, Math.sqrt(Math.max(0, v))));
          const order = [0, 1, 2].sort((a, b) => radii[b] - radii[a]);
          const maxIdx = order[0];
          const rMax = radii[maxIdx];
          const rMid = radii[order[1]];
          const mainAxis = new THREE.Vector3(vecs[0][maxIdx], vecs[1][maxIdx], vecs[2][maxIdx]).normalize();

          // Check camera line-of-sight alignment for elongated uncertainty
          if (rMax > rMid * 4) {
            const pObj = new THREE.Vector3(...obj.pos_world);
            let bestCam = null;
            let bestCos = 0;
            for (const camName of ['left', 'right', 'wrist']) {
              const c = estCams[camName];
              if (!c || !c.pos) continue;
              const ray = pObj.clone().sub(new THREE.Vector3(...c.pos)).normalize();
              const cs = Math.abs(ray.dot(mainAxis));
              if (cs > bestCos) {
                bestCos = cs;
                bestCam = camName;
              }
            }
            if (bestCam && bestCos >= 0.92) {
              pickInfo.rayAlign = `${bestCam} cam (cos ${bestCos.toFixed(2)}, ±${(rMax * 1000).toFixed(0)}mm)`;
            }
          }

          const showUncertainty = ex >= 0.3 || boundIds.has(obj.id) || state.showNoise;
          if (showUncertainty) {
            const p0 = new THREE.Vector3(...obj.pos_world);
            if (rMax > rMid * 10) {
              // Needle uncertainty: crisp ±1σ line with perpendicular end ticks
              const endA = p0.clone().addScaledVector(mainAxis, -rMax);
              const endB = p0.clone().addScaledVector(mainAxis, rMax);
              const perp = new THREE.Vector3(vecs[0][order[1]], vecs[1][order[1]], vecs[2][order[1]]).normalize();
              const tickHalf = Math.max(0.006, Math.min(0.014, rMid * 1.5));
              const segPts = [
                endA, endB,
                endA.clone().addScaledVector(perp, -tickHalf), endA.clone().addScaledVector(perp, tickHalf),
                endB.clone().addScaledVector(perp, -tickHalf), endB.clone().addScaledVector(perp, tickHalf),
              ];
              const lineGeo = new THREE.BufferGeometry().setFromPoints(segPts);
              const lineMat = new THREE.LineBasicMaterial({
                color: col,
                transparent: true,
                opacity: Math.max(0.18, Math.min(0.85, 0.15 + 0.7 * ex)),
              });
              const seg = new THREE.LineSegments(lineGeo, lineMat);
              seg.userData.pickInfo = pickInfo;
              this.beliefGroup.add(seg);
            } else {
              const ellMat = new THREE.MeshBasicMaterial({
                color: col,
                transparent: true,
                opacity: Math.max(0.05, Math.min(0.22, 0.04 + 0.18 * ex)),
                depthWrite: false,
                side: THREE.DoubleSide,
              });
              const ell = new THREE.Mesh(this.unitSphereGeo, ellMat);
              ell.position.copy(p0);
              const R = new THREE.Matrix4().set(
                vecs[0][0], vecs[0][1], vecs[0][2], 0,
                vecs[1][0], vecs[1][1], vecs[1][2], 0,
                vecs[2][0], vecs[2][1], vecs[2][2], 0,
                0, 0, 0, 1
              );
              ell.quaternion.setFromRotationMatrix(R);
              ell.scale.set(radii[0], radii[1], radii[2]);
              ell.userData.pickInfo = pickInfo;
              this.beliefGroup.add(ell);
            }
          }
        }
      }
    }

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
        opacity: 0.30,
      });
      const planeMesh = new THREE.Mesh(planeGeo, planeMat);
      planeMesh.position.set(cx, cy, cz + 0.001);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
      planeMesh.quaternion.copy(q);
      this.tablePlaneGroup.add(planeMesh);
    }

    this.clearGroup(this.candidatesGroup);
    const showCandsNow = !!layers.candidates && candBatch && candBatch.candidates
      && (state.selectedCandBatch >= 0 || state.activeTab === 'candidates' || Math.abs(frame.t - candBatch.t) <= 3.5);
    this.candidatesGroup.visible = showCandsNow;
    if (showCandsNow) {
      for (const c of candBatch.candidates) {
        const col = candidateColor(c);
        const ghost = await this.buildRealGhostGripper(c, col, !!c.chosen, candBatch.primitive);
        this.candidatesGroup.add(ghost);
      }
    }
  }

  async buildRealGhostGripper(c, hexColor, isChosen, primitive) {
    const grp = new THREE.Group();
    grp.position.set(c.pinch_pos[0], c.pinch_pos[1], c.pinch_pos[2]);
    grp.quaternion.set(c.quat_xyzw[0], c.quat_xyzw[1], c.quat_xyzw[2], c.quat_xyzw[3]);
    grp.userData.pickInfo = { kind: 'candidate', candidate: c, primitive };

    const bodyOpacity = isChosen ? 0.62 : 0.24;
    const bodyMat = new THREE.MeshStandardMaterial({
      color: hexColor,
      emissive: hexColor,
      emissiveIntensity: isChosen ? 0.32 : 0.14,
      transparent: true,
      opacity: bodyOpacity,
      depthWrite: false,
      roughness: 0.4,
    });
    // Distinct wrist-camera highlight: gold when camera faces table, ice-blue when camera is up
    const camColor = c.camera_table_side ? 0xfacc15 : 0xbae6fd;
    const camMat = new THREE.MeshStandardMaterial({
      color: camColor,
      emissive: camColor,
      emissiveIntensity: isChosen ? 0.45 : 0.20,
      transparent: true,
      opacity: isChosen ? 0.78 : 0.34,
      depthWrite: false,
      roughness: 0.35,
    });

    for (const part of GRIPPER_CAND_PARTS) {
      let geo = null;
      if (part.mesh) {
        geo = await this.loadMeshGeometry(part.mesh);
      } else if (part.box) {
        geo = new THREE.BoxGeometry(part.box[0], part.box[1], part.box[2]);
      }
      if (!geo) continue;
      const m = new THREE.Mesh(geo, part.isCam ? camMat : bodyMat);
      m.position.set(part.pos[0], part.pos[1], part.pos[2]);
      m.quaternion.set(part.quat[0], part.quat[1], part.quat[2], part.quat[3]);
      m.userData.pickInfo = grp.userData.pickInfo;
      grp.add(m);
    }
    return grp;
  }
}

function candidateColor(c) {
  if (c.chosen) return 0x06b6d4; // electric cyan (distinct from belief emerald)
  if (c.rejected_by === 'mujoco_penetration') return 0xe879f9; // magenta (distinct from belief red)
  if (c.rejected_by === 'swept_clearance' || c.rejected_by === 'chance_tool_clearance') return 0x8b5cf6; // violet
  if (c.rejected_by === 'ik_limits' || c.rejected_by === 'excluded_yaw') return 0x64748b; // slate
  return 0x38bdf8; // sky blue feasible alternative
}

function buildFrustum(camObj, hexColor, depth = 0.12) {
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
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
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
  const e = R.elements;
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
    const zDot = Math.min(1.0, Math.abs(e[10]));
    return (Math.acos(zDot) * 180) / Math.PI;
  }
  return quatAngleDeg(qBelief, qTruth);
}

function dist3(a, b) {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function findNearestTruth(beliefObj, truthObjs) {
  let best = null;
  let bestDist = Infinity;
  for (const tr of truthObjs || []) {
    if ((beliefObj.id === 'fixture') !== (tr.id === 'fixture')) continue;
    const d = dist3(beliefObj.pos_world, tr.pos_world);
    if (d < bestDist) {
      bestDist = d;
      best = tr;
    }
  }
  if (!best) return null;
  return {
    id: best.id,
    type_id: best.type_id,
    posErrMm: bestDist * 1000.0,
    oriErrDeg: symmetryOriErrDeg(beliefObj.quat_xyzw, best.quat_xyzw, beliefObj.type_id),
  };
}

function showPickTooltip(pickInfo, x, y) {
  const el = document.getElementById('pickTooltip');
  if (!pickInfo) {
    el.classList.add('hidden');
    return;
  }
  let html = '';
  if (pickInfo.kind === 'belief') {
    const b = pickInfo.obj;
    const nt = pickInfo.nearestTruth;
    const sdP = b.sd_mm ? `[${b.sd_mm.map((v) => v.toFixed(1)).join(', ')}] mm` : '—';
    const sdO = b.sd_deg ? `[${b.sd_deg.map((v) => v.toFixed(1)).join(', ')}]°` : '—';
    const clsTop = Object.entries(b.class_distribution || {})
      .sort((a, c) => c[1] - a[1])
      .slice(0, 4)
      .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
      .join(' · ');
    html = `
      <div class="pick-tooltip-head">
        <span class="pick-tooltip-title">Belief · ${b.id} (${b.type_id})</span>
        <button class="pick-tooltip-close" onclick="document.getElementById('pickTooltip').classList.add('hidden')">×</button>
      </div>
      <div class="pick-kv">
        <span class="k">Existence</span><span class="v">${Number(b.existence).toFixed(3)}</span>
        <span class="k">Held prob</span><span class="v">${Number(b.held_probability || 0).toFixed(3)} (${b.support || '—'})</span>
        <span class="k">1σ Pos</span><span class="v">${sdP}</span>
        <span class="k">1σ Ori</span><span class="v">${sdO}</span>
        ${pickInfo.rayAlign ? `<span class="k">LOS ray</span><span class="v">${escHtml(pickInfo.rayAlign)}</span>` : ''}
        <span class="k">Nearest truth</span><span class="v">${nt ? `${nt.id} (${nt.posErrMm.toFixed(1)}mm / ${nt.oriErrDeg.toFixed(1)}°)` : 'none'}</span>
      </div>
      <div class="pick-cls-list">${clsTop || '—'}</div>
    `;
  } else if (pickInfo.kind === 'truth') {
    html = `
      <div class="pick-tooltip-head">
        <span class="pick-tooltip-title">Truth · ${pickInfo.id} (${pickInfo.type_id})</span>
        <button class="pick-tooltip-close" onclick="document.getElementById('pickTooltip').classList.add('hidden')">×</button>
      </div>
      <div class="pick-kv">
        <span class="k">World pos</span><span class="v">[${pickInfo.pos_world.map((v) => (v * 1000).toFixed(1)).join(', ')}] mm</span>
      </div>
    `;
  } else if (pickInfo.kind === 'candidate') {
    const c = pickInfo.candidate;
    html = `
      <div class="pick-tooltip-head">
        <span class="pick-tooltip-title">Grasp Cand · ${c.chosen ? 'CHOSEN' : (c.rejected_by || 'feasible')}</span>
        <button class="pick-tooltip-close" onclick="document.getElementById('pickTooltip').classList.add('hidden')">×</button>
      </div>
      <div class="pick-kv">
        <span class="k">Primitive</span><span class="v">${pickInfo.primitive || '—'}</span>
        <span class="k">Yaw / Pitch</span><span class="v">${c.yaw_deg.toFixed(1)}° / ${c.pitch_deg.toFixed(0)}°</span>
        <span class="k">Cam − TCP Z</span><span class="v">${(c.cam_minus_tcp_z_m * 1000).toFixed(1)} mm (${c.camera_table_side ? 'TABLE SIDE' : 'UP'})</span>
        <span class="k">Margin</span><span class="v">${c.margin_m != null ? `${(c.margin_m * 1000).toFixed(1)} mm` : '—'}</span>
        <span class="k">Tray OK</span><span class="v">${c.tray_ok == null ? '—' : (c.tray_ok ? 'OK' : 'FAIL')}</span>
        <span class="k">Rank</span><span class="v">${c.rank_tuple ? `[${c.rank_tuple.slice(0, 4).map((v) => Number(v).toFixed(1)).join(', ')}]` : '—'}</span>
      </div>
    `;
  }
  el.innerHTML = html;
  el.classList.remove('hidden');
  // Position cleanly inside viewport bounds
  const wrap = el.parentElement.getBoundingClientRect();
  const left = Math.min(Math.max(10, x + 12), Math.max(10, wrap.width - 325));
  const top = Math.min(Math.max(10, y + 12), Math.max(10, wrap.height - 175));
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

// ---- UI Rendering ----
const viewer = new SceneViewer(document.getElementById('viewport3d'));

async function loadEpisodeList(preferredEpDir = null) {
  const res = await fetch('/api/episodes');
  const data = await res.json();
  state.episodes = data.episodes || [];
  const nEp = state.episodes.length;
  const nFail = state.episodes.filter((e) => !e.success || e.false_accept).length;
  document.getElementById('sidebarSubtitle').textContent = `${nEp} ${nEp === 1 ? 'episode' : 'episodes'} · ${nFail} failed`;
  renderSidebar();

  const urlParams = new URLSearchParams(window.location.search);
  const reqEp = preferredEpDir || urlParams.get('episode');
  const initial = (reqEp && state.episodes.find((e) => e.episode_id === reqEp || e.dir === reqEp)) || state.episodes[0];
  if (initial) {
    await selectEpisode(initial.dir);
  } else {
    clearCurrentEpisode();
  }
}

function clearCurrentEpisode() {
  state.playing = false;
  updatePlayButton();
  state.currentEp = null;
  state.meta = null;
  state.frames = [];
  state.truthFrames = [];
  state.events = [];
  state.candidates = [];
  state.analysis = null;
  state.customRegexTrace = null;
  state.customParseError = null;
  state.plannerRenderedEp = null;
  document.getElementById('taskTitle').textContent = 'No episodes';
  document.getElementById('seedChip').textContent = 'seed —';
  document.getElementById('taskInstruction').textContent = '—';
  document.getElementById('outcomeChips').innerHTML = '<span class="chip chip-muted">—</span>';
  document.getElementById('failureReasonBox').classList.add('hidden');
  document.getElementById('calInline').textContent = '';
  document.getElementById('frameCounter').textContent = '0 / 0 · 0.00s';
  renderRoboViewPanels(true);
}

function renderSidebar() {
  const container = document.getElementById('episodeList');
  const query = document.getElementById('epSearch').value.trim().toLowerCase();
  const failedOnlyWrap = document.getElementById('failedOnlyWrap');
  if (failedOnlyWrap) failedOnlyWrap.classList.toggle('hidden', state.sidebarMode !== 'episodes');

  if (state.sidebarMode === 'tasks') {
    const filteredTasks = (state.catalog || []).filter((t) => {
      if (!query) return true;
      return `${t.task_id} ${t.tier || ''} ${t.instruction || ''}`.toLowerCase().includes(query);
    });
    container.innerHTML = '';
    for (const t of filteredTasks) {
      const card = document.createElement('div');
      card.className = 'task-cat-item';
      const ordChip = t.ordered ? '<span class="chip chip-amber">ordered</span>' : '';
      const ng = Number(t.n_goals || 0);
      const goalLbl = `${ng} ${ng === 1 ? 'goal' : 'goals'}`;
      card.innerHTML = `
        <div class="task-cat-head">
          <span class="task-cat-id" title="${escHtml(t.task_id)}">${escHtml(t.task_id)}</span>
          <button class="task-cat-run" type="button">Run</button>
        </div>
        ${t.instruction ? `<div class="task-cat-instr" title="${escHtml(t.instruction)}">${escHtml(t.instruction)}</div>` : ''}
        <div class="task-cat-meta">
          <span class="chip chip-muted mono">${escHtml(t.tier || '—')}</span>
          <span class="mono">${goalLbl}</span>
          ${ordChip}
        </div>
      `;
      card.querySelector('.task-cat-run').addEventListener('click', () => {
        const inp = document.getElementById('runTaskInput');
        if (inp) inp.value = t.task_id;
        document.getElementById('runTaskForm')?.requestSubmit();
      });
      container.appendChild(card);
    }
    if (!filteredTasks.length) {
      container.innerHTML = '<div style="padding:12px;color:var(--text-dim);font-size:11.5px;">No matching tasks.</div>';
    }
    return;
  }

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
    const h = ep.health;
    let healthChips = '';
    if (h) {
      if (h.held_total > 0) {
        const cls = h.held_tracked < h.held_total ? 'chip-amber' : 'chip-green';
        healthChips += `<span class="chip ${cls}" title="Held part tracked frames">held ${h.held_tracked}/${h.held_total}</span>`;
      }
      if (h.ghost_frames > 0) {
        healthChips += `<span class="chip chip-red" title="Ghost copies left at pick spot">ghost ${h.ghost_frames}</span>`;
      }
      if (h.air_dup_frames > 0) {
        healthChips += `<span class="chip chip-amber" title="Airborne duplicate belief frames">dups ${h.air_dup_frames}</span>`;
      }
      if (h.conf_wrong > 0) {
        healthChips += `<span class="chip chip-red" title="Confidently wrong object-frames">wrong ${h.conf_wrong}</span>`;
      }
    }
    btn.innerHTML = `
      <div class="ep-top">
        <span class="ep-name" title="${ep.task_id}">${ep.task_id}</span>
        <span class="ep-seed">#${ep.seed}</span>
      </div>
      <div class="ep-chips">${physChip}${faChip}${frChip}${healthChips}</div>
      <div class="ep-fail">${ep.failure ? ep.failure : (ep.seconds != null ? `${ep.seconds}s · ${ep.n_frames}f` : '')}</div>
    `;
    btn.addEventListener('click', () => selectEpisode(ep.dir));
    container.appendChild(btn);
  }
  if (!filtered.length) {
    container.innerHTML = '<div style="padding:12px;color:var(--text-dim);font-size:11.5px;">No matching episodes.</div>';
  }
}

async function selectEpisode(epDir) {
  state.playing = false;
  updatePlayButton();
  state.currentEp = epDir;
  renderSidebar();

  const [meta, frames, truthFrames, events, candidates, analysis] = await Promise.all([
    fetch(`/episodes/${epDir}/meta.json`).then((r) => r.json()),
    fetch(`/episodes/${epDir}/frames.json`).then((r) => r.json()),
    fetch(`/episodes/${epDir}/truth.json`).then((r) => r.json()).catch(() => []),
    fetch(`/episodes/${epDir}/events.json`).then((r) => r.json()).catch(() => []),
    fetch(`/episodes/${epDir}/candidates.json`).then((r) => r.json()).catch(() => []),
    fetch(`/api/episode/${encodeURIComponent(epDir)}/analysis`).then((r) => r.json()).catch(() => null),
  ]);

  state.meta = meta;
  state.frames = frames || [];
  state.truthFrames = truthFrames || [];
  state.events = events || [];
  state.candidates = candidates || [];
  state.analysis = analysis;
  state.customRegexTrace = null;
  state.customParseError = null;
  state.selectedAstarCall = 0;
  state.plannerRenderedEp = null;
  state.plannerRenderedCall = -1;
  state.frameIdx = 0;
  state.selectedCandBatch = -1;

  const titleEl = document.getElementById('taskTitle');
  titleEl.textContent = meta.task_id || epDir;
  titleEl.title = meta.task_id || epDir;
  document.getElementById('seedChip').textContent = `seed ${meta.seed}`;
  const instrEl = document.getElementById('taskInstruction');
  instrEl.textContent = meta.instruction || meta.description || '—';
  instrEl.title = instrEl.textContent;
  document.getElementById('commitBadge').textContent = `${meta.commit_sha || '—'} · ${meta.seconds ?? '—'}s`;

  const chips = [];
  if (meta.false_accept) {
    chips.push('<span class="chip chip-amber">FALSE ACCEPT</span>');
  } else if (meta.success) {
    chips.push('<span class="chip chip-green">PASS</span>');
  } else {
    chips.push('<span class="chip chip-red">FAIL</span>');
  }
  if (meta.success && !meta.symbolic_success) {
    chips.push('<span class="chip chip-muted">sym fail</span>');
  }
  document.getElementById('outcomeChips').innerHTML = chips.join('');

  const failBox = document.getElementById('failureReasonBox');
  if (meta.failure) {
    failBox.textContent = meta.failure;
    failBox.title = meta.failure;
    failBox.classList.remove('hidden');
  } else {
    failBox.textContent = '';
    failBox.classList.add('hidden');
  }

  const cal = meta.camera_localization || {};
  const lc = cal.cameras && cal.cameras.left;
  const rc = cal.cameras && cal.cameras.right;
  const pl = cal.plane;
  const calParts = [];
  if (lc) calParts.push(`L:${lc.translation_error_mm.toFixed(1)}mm/${lc.rotation_error_deg.toFixed(2)}°`);
  if (rc) calParts.push(`R:${rc.translation_error_mm.toFixed(1)}mm/${rc.rotation_error_deg.toFixed(2)}°`);
  if (pl) calParts.push(`Tbl:${pl.height_error_mm.toFixed(1)}mm/${pl.tilt_error_deg.toFixed(2)}°`);
  document.getElementById('calInline').textContent = calParts.join(' · ');

  const batchSel = document.getElementById('candBatchSelect');
  batchSel.innerHTML = '<option value="-1">Auto (nearest t)</option>';
  state.candidates.forEach((b, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = `#${idx + 1} t=${b.t.toFixed(1)}s ${b.primitive} (${b.candidates.length})`;
    batchSel.appendChild(opt);
  });
  document.getElementById('tabCandidatesBtn').textContent = `Grasp Candidates (${state.candidates.length})`;

  const slider = document.getElementById('frameSlider');
  slider.max = String(Math.max(0, state.frames.length - 1));
  slider.value = '0';
  renderTimelineMarkers();
  renderEventsPane();

  await viewer.initEpisodeGeoms(meta.geoms_static);
  viewer.resize();
  renderRoboViewPanels(true);
  await renderCurrentFrame();
}

function openLightbox(src, label) {
  const lb = document.getElementById('rvLightbox');
  const img = document.getElementById('rvLightboxImg');
  const title = document.getElementById('rvLightboxTitle');
  if (!lb || !img || !title) return;
  img.src = src;
  title.textContent = label || '';
  lb.classList.remove('hidden');
}

function seekToTime(t) {
  state.frameIdx = findFrameIndexForTime(t);
  document.getElementById('frameSlider').value = String(state.frameIdx);
  renderCurrentFrame();
}

function renderRoboViewPanels(force = false) {
  const frame = state.frames[state.frameIdx];
  const curT = frame ? Number(frame.t || 0) : 0;

  if (state.workspaceView === 'inputs' || force) {
    renderInputsAndRegex(state.analysis, document.getElementById('view-inputs'), {
      customRegexTrace: state.customRegexTrace,
      parseError: state.customParseError,
      onParseCustom: async (text) => {
        try {
          const res = await fetch('/api/parse-instruction', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ instruction: text }),
          });
          const rx = await res.json();
          if (!res.ok) {
            state.customParseError = rx.error || `HTTP ${res.status}`;
          } else {
            state.customParseError = null;
            state.customRegexTrace = rx;
          }
          renderRoboViewPanels(true);
        } catch (err) {
          state.customParseError = String(err);
          renderRoboViewPanels(true);
        }
      },
      onResetCustom: () => {
        state.customRegexTrace = null;
        state.customParseError = null;
        renderRoboViewPanels(true);
      },
      onZoomImage: openLightbox,
    });
  }

  if (state.workspaceView === 'planner') {
    const plannerRoot = document.getElementById('view-planner');
    const needsFullRender =
      force ||
      state.plannerRenderedEp !== state.currentEp ||
      state.plannerRenderedCall !== state.selectedAstarCall;
    if (needsFullRender) {
      state.plannerRenderedEp = state.currentEp;
      state.plannerRenderedCall = state.selectedAstarCall;
      renderPlannerDynamics(state.analysis, curT, plannerRoot, {
        selectedCallIdx: state.selectedAstarCall,
        onSelectCall: (idx) => {
          state.selectedAstarCall = idx;
          renderRoboViewPanels(true);
        },
        onSeekTime: seekToTime,
      });
    } else {
      updatePlannerActiveTime(state.analysis, curT, plannerRoot);
    }
  }
}

function switchWorkspaceView(viewName) {
  state.workspaceView = viewName;
  document.querySelectorAll('.ws-tab').forEach((b) => b.classList.toggle('active', b.dataset.ws === viewName));
  document.getElementById('view-replay').classList.toggle('hidden', viewName !== 'replay');
  document.getElementById('view-inputs').classList.toggle('hidden', viewName !== 'inputs');
  document.getElementById('view-planner').classList.toggle('hidden', viewName !== 'planner');
  if (viewName === 'replay') {
    viewer.resize();
  } else {
    renderRoboViewPanels(true);
  }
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

  const notable = state.events.filter((e) => e.kind !== 'stage' || e.summary.startsWith('enter ') || e.primitive === 'localize_cameras');
  const shown = notable.length ? notable : state.events;

  shown.forEach((ev) => {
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

function renderEventsPane() {
  const body = document.getElementById('eventsPaneBody');
  body.innerHTML = '';
  for (const ev of state.events) {
    const row = document.createElement('div');
    row.className = 'ev-detail-row';
    const dotColor = ev.kind === 'failure' ? '#ef4444' : ev.kind === 'grasp' ? '#22c55e' : ev.kind === 'release' ? '#06b6d4' : '#818cf8';
    row.innerHTML = `
      <span style="display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
        <i class="dot" style="background:${dotColor}"></i>
        <strong class="mono">${ev.t.toFixed(2)}s</strong>
        <span>${ev.summary}</span>
      </span>
      <span class="chip chip-muted">${ev.kind}</span>
    `;
    row.addEventListener('click', () => {
      state.frameIdx = findFrameIndexForTime(ev.t);
      document.getElementById('frameSlider').value = String(state.frameIdx);
      renderCurrentFrame();
    });
    body.appendChild(row);
  }
}

function getActiveCandidateBatch(tNow) {
  if (!state.candidates.length) return null;
  if (state.selectedCandBatch >= 0 && state.selectedCandBatch < state.candidates.length) {
    return state.candidates[state.selectedCandBatch];
  }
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
  document.getElementById('stageChip').textContent = frame.stage || '—';
  document.getElementById('gripperChip').textContent = `grip ${frame.gripper_meas.toFixed(2)}/${frame.gripper_cmd.toFixed(2)}`;
  document.getElementById('frameCounter').textContent = `${state.frameIdx + 1}/${state.frames.length} · ${frame.t.toFixed(2)}s`;

  for (const v of ['wrist', 'left', 'right']) {
    const mode = state.camModes[v];
    const img = document.getElementById(`img-${v}`);
    img.src = `/episodes/${state.currentEp}/frames/f${kPad}_${v}_${mode}.jpg`;
  }

  renderErrorTable(frame, truthFrame);
  const batch = getActiveCandidateBatch(frame.t);
  renderCandidatesTable(batch);
  await viewer.updateFrame(frame, truthFrame, state.layers, batch);
  if (state.workspaceView === 'planner') {
    renderRoboViewPanels(false);
  }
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
      posErr: posErrMm != null ? `${posErrMm.toFixed(1)}mm` : '—',
      sdPos: `${sdPosMm.toFixed(1)}mm`,
      oriErr: oriErrDeg != null ? `${oriErrDeg.toFixed(1)}°` : '—',
      sdOri: `${sdOriDeg.toFixed(1)}°`,
      status,
    });
  }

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
      status: 'MISSING',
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
  tbody.innerHTML = '';
  if (!batch) {
    tbody.innerHTML = '<tr><td colspan="7" style="color:var(--text-dim);padding:10px;">No grasp candidates logged.</td></tr>';
    return;
  }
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
    const marginStr = c.margin_m != null ? `${(c.margin_m * 1000).toFixed(1)}mm` : '—';
    const trayStr = c.tray_ok === null || c.tray_ok === undefined ? '—' : (c.tray_ok ? 'OK' : 'FAIL');
    const rankStr = c.rank_tuple ? `[${c.rank_tuple.slice(0, 4).map((v) => Number(v).toFixed(1)).join(', ')}]` : '—';

    tr.innerHTML = `
      <td class="mono">${c.yaw_deg.toFixed(1)}° / ${c.pitch_deg.toFixed(0)}°</td>
      <td class="mono">${(c.cam_minus_tcp_z_m * 1000).toFixed(1)}mm</td>
      <td>${camSide}</td>
      <td>${rejLabel}</td>
      <td class="mono">${marginStr}</td>
      <td class="mono">${trayStr}</td>
      <td class="mono">${rankStr}</td>
    `;
    tbody.appendChild(tr);
  }
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
  document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === `pane-${tabName}`));
  document.getElementById('noiseToggleWrap').classList.toggle('hidden', tabName !== 'errors');
  document.getElementById('candBatchSelect').classList.toggle('hidden', tabName !== 'candidates');
  renderCurrentFrame();
}

function updatePlayButton() {
  document.getElementById('btnPlay').textContent = state.playing ? '❚❚ Pause' : '▶ Play';
}

function playbackLoop(ts) {
  if (state.playing && state.frames.length > 1) {
    const intervalMs = 500 / state.speed;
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

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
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
    document.querySelectorAll('.sync-btn').forEach((b) => b.classList.remove('active-sync'));
    renderCurrentFrame();
  });
});

document.querySelectorAll('.sync-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode;
    document.querySelectorAll('.sync-btn').forEach((b) => b.classList.toggle('active-sync', b === btn));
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
  if (e.code === 'Escape') {
    const lb = document.getElementById('rvLightbox');
    if (lb && !lb.classList.contains('hidden')) {
      lb.classList.add('hidden');
      return;
    }
  }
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

document.getElementById('legendToggleBtn')?.addEventListener('click', (e) => {
  const leg = document.getElementById('viewportLegend');
  if (!leg) return;
  const open = leg.classList.toggle('hidden');
  e.currentTarget.classList.toggle('active', !open);
});

window.__dashboard = { state, viewer, selectEpisode, renderCurrentFrame, switchTab, switchWorkspaceView };

document.querySelectorAll('.ws-tab').forEach((btn) => {
  btn.addEventListener('click', () => switchWorkspaceView(btn.dataset.ws));
});

document.querySelectorAll('.sb-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.sidebarMode = btn.dataset.sbMode;
    document.querySelectorAll('.sb-tab').forEach((b) => b.classList.toggle('active', b === btn));
    renderSidebar();
  });
});

document.getElementById('rvLightboxClose')?.addEventListener('click', () => {
  document.getElementById('rvLightbox').classList.add('hidden');
});
document.getElementById('rvLightbox')?.addEventListener('click', (e) => {
  if (e.target.id === 'rvLightbox') e.target.classList.add('hidden');
});

const pickFolderBtn = document.getElementById('pickFolderBtn');
if (pickFolderBtn && window.roboview && window.roboview.isElectron) {
  pickFolderBtn.classList.remove('hidden');
  pickFolderBtn.addEventListener('click', async () => {
    try {
      const dir = await window.roboview.pickEpisodesDir();
      if (!dir) return;
      const res = await fetch('/api/episodes-dir', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: dir }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        window.alert(err.error || `Failed to open folder (${res.status})`);
        return;
      }
      await loadEpisodeList();
    } catch (err) {
      window.alert(String(err));
    }
  });
}

async function initTaskRunner() {
  const form = document.getElementById('runTaskForm');
  const taskInput = document.getElementById('runTaskInput');
  const datalist = document.getElementById('taskOptions');
  const seedInput = document.getElementById('runSeedInput');
  const perturbToggle = document.getElementById('runPerturbToggle');
  const backendSelect = document.getElementById('runBackendSelect');
  const stopColabBtn = document.getElementById('stopColabBtn');
  const runBtn = document.getElementById('runTaskBtn');
  const stopBtn = document.getElementById('stopRunBtn');
  const statusEl = document.getElementById('runStatus');
  if (!form || !taskInput || !datalist) return;

  const syncBackendButtonLabel = () => {
    if (!backendSelect || !runBtn) return;
    const val = backendSelect.value;
    runBtn.textContent = val.startsWith('colab:') ? `Run · ${val.split(':')[1]}` : 'Run';
  };
  if (backendSelect) {
    const saved = window.localStorage.getItem('roboview.backend');
    if (saved && [...backendSelect.options].some((o) => o.value === saved)) {
      backendSelect.value = saved;
    }
    syncBackendButtonLabel();
    backendSelect.addEventListener('change', () => {
      window.localStorage.setItem('roboview.backend', backendSelect.value);
      syncBackendButtonLabel();
    });
  }

  const refreshColabStatus = async () => {
    try {
      const res = await fetch('/api/colab/status');
      const st = await res.json();
      if (backendSelect && !st.available) {
        backendSelect.value = 'local';
        syncBackendButtonLabel();
        for (const opt of backendSelect.options) {
          if (opt.value.startsWith('colab:')) opt.disabled = true;
        }
      }
      if (stopColabBtn) {
        stopColabBtn.classList.toggle('hidden', !st.active);
      }
    } catch (_) {
      // ignore
    }
  };
  refreshColabStatus();

  if (stopColabBtn) {
    stopColabBtn.addEventListener('click', async () => {
      stopColabBtn.disabled = true;
      setStatus('Stopping Colab VM…', 'running');
      try {
        const res = await fetch('/api/colab/stop', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
        });
        setStatus(res.ok ? 'Colab VM stopped' : 'Stop VM failed', res.ok ? 'done' : 'error');
      } finally {
        stopColabBtn.disabled = false;
        refreshColabStatus();
      }
    });
  }

  try {
    const res = await fetch('/api/tasks');
    const data = await res.json();
    state.catalog = data.catalog || [];
    datalist.innerHTML = '';
    for (const t of data.tasks || []) {
      const opt = document.createElement('option');
      opt.value = t;
      datalist.appendChild(opt);
    }
    if (state.sidebarMode === 'tasks') renderSidebar();
  } catch (err) {
    console.error('Failed to load task list', err);
  }

  let activeRunId = null;
  let pollTimer = null;

  const setStatus = (text, cls = '') => {
    if (!text) {
      statusEl.classList.add('hidden');
      return;
    }
    statusEl.textContent = text;
    statusEl.className = `run-status ${cls}`.trim();
  };

  if (stopBtn) {
    stopBtn.addEventListener('click', async () => {
      if (!activeRunId) return;
      stopBtn.disabled = true;
      try {
        const res = await fetch(`/api/runs/${encodeURIComponent(activeRunId)}/cancel`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.cancelled) {
          stopBtn.classList.add('hidden');
          runBtn.disabled = false;
          setStatus('Stopped', 'error');
          if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
          }
          activeRunId = null;
        } else {
          setStatus('Cancel failed', 'error');
        }
      } finally {
        stopBtn.disabled = false;
      }
    });
  }

  let pollTicks = 0;
  const pollRuns = async () => {
    try {
      const res = await fetch('/api/runs');
      const data = await res.json();
      const runs = data.runs || [];
      const cur = activeRunId ? runs.find((r) => r.id === activeRunId) : runs[0];
      if (!cur) return;
      if (cur.status === 'running') {
        const dt = Math.max(0, Math.round(Date.now() / 1000 - cur.started_at));
        const stage = cur.stage || `Running ${cur.task}`;
        setStatus(`${stage} (${dt}s)`, 'running');
        runBtn.disabled = true;
        if (stopBtn) stopBtn.classList.remove('hidden');
        pollTicks += 1;
        if (cur.backend === 'colab' && pollTicks % 3 === 1) {
          refreshColabStatus();
        }
      } else {
        clearInterval(pollTimer);
        pollTimer = null;
        runBtn.disabled = false;
        if (stopBtn) stopBtn.classList.add('hidden');
        activeRunId = null;
        refreshColabStatus();
        if (cur.status === 'done') {
          setStatus(`Finished ${cur.task}`, 'done');
          await loadEpisodeList(cur.episode_id);
        } else {
          setStatus(`${cur.status === 'cancelled' ? 'Stopped' : 'Error'}: ${cur.error || cur.task}`, 'error');
        }
      }
    } catch (_) {
      // ignore transient poll errors
    }
  };

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const task = taskInput.value.trim();
    if (!task) return;
    const rawBackend = backendSelect ? backendSelect.value : 'local';
    const isColab = rawBackend.startsWith('colab:');
    const gpu = isColab ? rawBackend.split(':')[1] : 'L4';
    if (isColab && !window.confirm(`Run ${task} on Colab ${gpu}?`)) {
      return;
    }
    runBtn.disabled = true;
    setStatus(isColab ? `Starting Colab ${gpu}…` : `Starting ${task}…`, 'running');
    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          task,
          seed: Number(seedInput.value || 6000),
          perturb_cameras: Boolean(perturbToggle.checked),
          backend: isColab ? 'colab' : 'local',
          gpu,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setStatus(data.error || 'Run failed', 'error');
        runBtn.disabled = false;
        return;
      }
      activeRunId = data.run.id;
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = setInterval(pollRuns, 2000);
      pollRuns();
    } catch (err) {
      setStatus(String(err), 'error');
      runBtn.disabled = false;
    }
  });
}

loadEpisodeList();
initTaskRunner();
