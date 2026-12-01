"""Runs under Kit's Python. Replicator ground truth exists only in saved evaluation records."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose(readback):
    pos, quat = readback
    T = np.eye(4)
    T[:3, 3] = pos
    T[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    return T


def split(T):
    T = np.asarray(T)
    return T[:3, 3], np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)


def capture(spec, deadline=float("inf")):
    import omni.replicator.core as rep
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from sim.env.official_cell_env import OfficialCellIsaacEnv

    scenes = json.loads(spec.read_text())
    pool = {f"p{i}_{pid}": pid for s in scenes for i, pid in enumerate(s["ids"])}

    class CaptureCell(OfficialCellIsaacEnv):
        # The stock pool silently drops missing parts and cannot represent two copies.
        def _spawn_all_kit_parts(self):
            UsdGeom.Xform.Define(self.stage, "/World/Parts")
            for bid, pid in pool.items():
                self.parts[bid] = self._spawn_part(bid, pid)
            # Replay static geometry directly in USD. PhysX and Hydra must not
            # maintain independent transforms for these frozen evaluation targets.
            for path in ["/World/Fixture", *(part.prim_path for part in self.parts.values())]:
                root = self.stage.GetPrimAtPath(path)
                if root.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(root).CreateRigidBodyEnabledAttr(False)
                for prim in Usd.PrimRange(root):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

        def _init_rigid_prims(self):
            # Both /World and /World/Parts are identity parents. One replay op
            # replaces all authored local transforms, including the fixture offset.
            self.replay_ops = {}
            for path in ["/World/Fixture", *(part.prim_path for part in self.parts.values())]:
                xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
                xf.ClearXformOpOrder()
                self.replay_ops[path] = xf.AddTransformOp(opSuffix="capture")

        def replay(self, path, target):
            self.replay_ops[path].Set(Gf.Matrix4d(*np.asarray(target).T.flatten().tolist()))

        def read_pose(self, path):
            xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
            return np.array(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

        def reset(self, task_id, seed):
            # Do not step or use the policy/goal-image path. All poses come from the frozen scene.
            return None

    cell = CaptureCell()
    if len(cell.arm_dof_indices) != 6 or not cell.cams["wrist"].prim_path.endswith(
        "tool_mount/OfficialWristCam"
    ):
        raise RuntimeError("URDF import did not preserve six joints and the tool_mount wrist bracket")
    views = ("left", "right", "wrist")
    ann = {}
    for v in views:
        product = rep.create.render_product(cell.cams[v].prim_path, (640, 360))
        ann[v] = {}
        for key in ("rgb", "distance_to_image_plane", "instance_id_segmentation"):
            a = rep.AnnotatorRegistry.get_annotator(
                key, init_params={"colorize": False} if key == "instance_id_segmentation" else None
            )
            a.attach(product)
            ann[v][key] = a
    parity = []
    for s in scenes:
        if time.time() > deadline:
            # Budget stop between scenes: every saved scene is complete, later ones are absent.
            print("DEADLINE", s["task"], s["seed"], flush=True)
            break
        started = time.time()
        active = [f"p{i}_{pid}" for i, pid in enumerate(s["ids"])]
        for bid, part in cell.parts.items():
            UsdGeom.Imageable(cell.stage.GetPrimAtPath(part.prim_path)).GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if bid in active else UsdGeom.Tokens.invisible
            )
        for bid, T in zip(active, s["part_poses"], strict=True):
            cell.replay(cell.parts[bid].prim_path, T)
        cell.replay("/World/Fixture", s["fixture"])
        for v in views[:2]:
            c = cell.cams[v]
            target = s["camera"][v]
            c.set_world_pose(*split(target["T_wc"]), camera_axes="ros")
            c.set_focal_length(c.get_horizontal_aperture() * target["K"][0][0] / 640)
        for i, q in enumerate(s["configurations"]):
            # Replicator pauses the timeline after each orchestrator.step. Without
            # play(), subsequent world.step calls render the last link transforms.
            cell.world.play()
            cell.q_target = np.array(q)
            cell._apply_targets(teleport=True)
            # set_joint_positions changes encoder state immediately, but USD link poses
            # (including the wrist camera) still belong to the preceding physics tick.
            cell.world.step(render=True)
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            for v in views:
                c = cell.cams[v]
                rgb = np.asarray(ann[v]["rgb"].get_data())[:, :, :3].copy()
                z = np.asarray(ann[v]["distance_to_image_plane"].get_data()).reshape(360, 640).copy()
                report = ann[v]["instance_id_segmentation"].get_data()
                seg = np.asarray(report["data"]).reshape(360, 640)
                paths = {int(k): str(p) for k, p in report["info"]["idToLabels"].items()}
                labels = np.zeros_like(seg, dtype=np.int16)
                for k, bid in enumerate(active, 1):
                    root = cell.parts[bid].prim_path
                    labels[
                        np.isin(
                            seg,
                            [
                                idx
                                for idx, path in paths.items()
                                if path == root or path.startswith(root + "/")
                            ],
                        )
                    ] = k
                table = np.isin(seg, [idx for idx, p in paths.items() if p == "/World/TableTopVisual"])
                if rgb.shape != (360, 640, 3) or not table.any() or not np.isfinite(z[table]).all():
                    raise RuntimeError(f"missing RGB, axial depth or table instance for {v}: {paths}")
                T_wc = pose(c.get_world_pose(camera_axes="ros"))
                kit_K = np.asarray(c.get_intrinsics_matrix())
                # Kit reports the principal point in pixel-edge coordinates; the Exposure contract
                # and every stored K use OpenCV pixel centres.
                K = kit_K.copy()
                K[:2, 2] -= 0.5
                T_wo = [cell.read_pose(cell.parts[bid].prim_path) for bid in active]
                name = f"{s['task']}_{s['seed']}_{i}_{v}"
                np.savez_compressed(
                    spec.parent / f"{name}.npz",
                    rgb=rgb,
                    z=z,
                    labels=labels,
                    table=table,
                    T_wc=T_wc,
                    K=K,
                    kit_K=kit_K,
                    pixel_origin="opencv_centre",
                    T_wo=T_wo,
                    T_world_fixture=cell.read_pose("/World/Fixture"),
                    ids=s["ids"],
                    q=cell.robot.get_joint_positions()[cell.arm_dof_indices],
                    view=v,
                    task=s["task"],
                    seed=s["seed"],
                    pose_index=i,
                )
                if not i:
                    other = np.array(s["camera"][v]["T_wc"])
                    parity.append(
                        {
                            "frame": name,
                            "visible_part_pixels": int(np.sum(labels > 0)),
                            "K_delta": (K - np.array(s["camera"][v]["K"])).tolist(),
                            "seconds": time.time() - started,
                            "camera_mm": float(1000 * np.linalg.norm(T_wc[:3, 3] - other[:3, 3])),
                            "camera_deg": float(
                                np.rad2deg(Rotation.from_matrix(T_wc[:3, :3] @ other[:3, :3].T).magnitude())
                            ),
                            "part_mm": [
                                float(1000 * np.linalg.norm(t[:3, 3] - np.asarray(o)[:3, 3]))
                                for t, o in zip(T_wo, s["part_poses"], strict=True)
                            ],
                        }
                    )
                    if v == "wrist":
                        print("WRIST_PARITY", name, T_wc[:3, 3], other[:3, 3], flush=True)
        print("SCENE", s["task"], s["seed"], f"{time.time() - started:.1f}s", flush=True)
    if not any(p["visible_part_pixels"] for p in parity):
        raise RuntimeError("instance annotator did not identify any parts")
    (spec.parent / "parity.json").write_text(json.dumps(parity))


if __name__ == "__main__":
    from isaacsim import SimulationApp

    spec = Path(sys.argv[1])
    deadline = float(sys.argv[2]) if len(sys.argv) > 2 else float("inf")
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    try:
        capture(spec, deadline)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    app.close()
