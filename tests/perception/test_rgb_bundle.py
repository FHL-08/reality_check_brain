import json
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from brain.perception.exposure import stored_intrinsics
from brain.perception.online_calibration import contact_pose, project_points, retract
from brain.perception.multicam_fusion import MultiCamPerception
from brain.perception.pose_distribution import block_scale, cell, hierarchy
from scripts.modal_perception_rgb_eval import synthetic_frames

ROOT = Path(__file__).resolve().parents[2]


def visible_fixture_count(path, local):
    with np.load(path) as f:
        T_camera_fixture = np.linalg.solve(f["T_wc"], f["T_world_fixture"])
        xyz = local @ T_camera_fixture[:3, :3].T + T_camera_fixture[:3, 3]
        uv = (xyz @ stored_intrinsics(f).T)[:, :2] / xyz[:, 2:]
        visible = (xyz[:, 2] > 0) & ((uv >= 0) & (uv < [640, 360])).all(axis=1)
        return int(np.sum(visible))


def hand_state(scene, frame):
    scene.ref.set_joints(frame.q, frame.opening)
    site = scene.ref.data.site("gripperframe")
    H = np.eye(4)
    H[:3, :3] = site.xmat.reshape(3, 3)
    H[:3, 3] = site.xpos
    pads = [scene.ref.data.geom(f"gripper/{side}_pad1") for side in ("left", "right")]
    centre = (pads[0].xpos + pads[1].xpos) / 2
    return H, centre, scene.ref.model.geom("gripper/left_pad1").size.copy(), scene.ref.aperture


def test_rgb_bundle_side_calibration_and_wrist_fixture_visibility(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "contestant_pack/reality-check-practice/engine"))
    scene = MultiCamPerception(ROOT / "out/perception_models", ROOT / "assets/official")
    try:
        truth = {}
        for view in ("left", "right"):
            with np.load(ROOT / "out/perception_isaac" / f"bolt_to_tray_0_0_{view}.npz") as f:
                truth[view] = f["T_wc"].copy()
        perturbation = np.r_[0.025, -0.025, 0.02, 0.02, -0.025, 0.02]
        nominal = {view: retract(truth[view], perturbation) for view in truth}

        obs = []
        for _, bundle in islice(synthetic_frames("isaac", 0), 2):
            for frame in bundle:
                obs.append(scene.observe(0, frame)[0])

        fit = scene.calibrate(obs, nominal, [0.0, 0.0, 0.0])

        for view in ("left", "right"):
            translation_error = np.linalg.norm(fit.side[view][:3, 3] - truth[view][:3, 3])
            rotation_error = np.degrees(
                Rotation.from_matrix(fit.side[view][:3, :3] @ truth[view][:3, :3].T).magnitude()
            )
            # Two-pose prefix measured 2.81/1.87 mm and .283/.198 deg; allow 1 mm and .1 deg.
            assert translation_error < {"left":.0039,"right":.0029}[view], f"{view}: {translation_error} m"
            assert rotation_error < {"left":.39,"right":.30}[view], f"{view}: {rotation_error} deg"
            e=np.r_[fit.side[view][:3,3]-truth[view][:3,3],
                    Rotation.from_matrix(fit.side[view][:3,:3]@truth[view][:3,:3].T).as_rotvec()]
            j=("left","right").index(view)*6
            assert .2 < e@np.linalg.solve(fit.covariance[j:j+6,j:j+6],e) < 12.592

        first_wrist_fixture = fit.responsibilities[4]
        second_wrist_fixture = fit.responsibilities[2 * (len(obs) - 1)]
        assert float(np.sum(first_wrist_fixture)) > 8.0
        assert float(np.sum(second_wrist_fixture)) < 0.01

        first_count = visible_fixture_count(ROOT / "out/perception_isaac" / "bolt_to_tray_0_0_wrist.npz", scene.local)
        second_count = visible_fixture_count(ROOT / "out/perception_isaac" / "bolt_to_tray_0_1_wrist.npz", scene.local)
        assert first_count >= 12
        assert second_count == 0

        first = next(synthetic_frames("isaac", 0))[1]
        raw=[]
        estimate=scene.objects.estimate
        def record(*args,**kwargs):
            result=estimate(*args,**kwargs)
            if kwargs.get("held_centre") is None:
                raw.extend(result)
            return result
        monkeypatch.setattr(scene.objects,"estimate",record)
        initial = scene.measure(first, fit, 0)
        bolts = [o for o in initial.objects if o.type_id == "bolt" and o.existence_probability>.95]
        assert len(bolts) == 1
        assert max(bolts[0].class_distribution, key=bolts[0].class_distribution.get) == "bolt_m30x100"
        assert sum(bolts[0].class_distribution.values()) == pytest.approx(1.0)
        assert bolts[0].symmetry_modes.to_dict() == {"group": "C6", "axis": [1, 0, 0]}
        items={o.id:o for o in initial.objects}
        model=json.loads((ROOT/"brain/perception/measurement.json").read_text())
        serial={}
        for source in raw:
            serial[source["class"]]=serial.get(source["class"],0)+1
            item=items[f'{source["class"]}:{serial[source["class"]]}']
            if any(m.get("support")=="hand" for m in item.pose_modes):
                continue  # merged with its hand alternative; checked in the moving-hand test
            mode=source["pose_modes"][0]
            keys=hierarchy(source["object_type"],len(source["views"]),mode["label"])
            d=np.repeat(np.sqrt(model["scales"][cell(model["scales"],keys)]),3)*block_scale(model["tail"][cell(model["tail"],keys[:3])])
            base=np.asarray(mode["covariance"]); shared=np.asarray(mode["shared_covariance"])
            oracle=(base-shared)*np.outer(d,d)+shared
            np.testing.assert_allclose(item.pose_covariance,(oracle+oracle.T)*.5)
        assert initial.empty_hand_probability+sum(o.probability for o in initial.held_parts)==pytest.approx(1.)
        assert initial.world_frame=="survey_world_z_up_nominal_table"

        s = scene.measure(bundle, fit, 0)
        fixtures = [o for o in s.objects if o.type_id == "fixture"]
        assert len(fixtures) == 1
        ids = [o.id for o in s.objects]
        assert len(ids) == len(set(ids))
        for obj in s.objects:
            covariance = np.asarray(obj.pose_covariance)
            assert covariance.shape == (6, 6)
            assert np.min(np.linalg.eigvalsh((covariance + covariance.T) / 2)) >= -1e-10
            assert obj.pose.rot_matrix().shape == (3, 3)
        table_covariance = np.asarray(s.table.covariance)
        assert table_covariance.shape == (4, 4)
        assert np.min(np.linalg.eigvalsh((table_covariance + table_covariance.T) / 2)) >= -1e-10
        assert np.linalg.norm(s.table.normal) == pytest.approx(1.0)
        single=scene.measure(first[:1],fit,999)
        assert single.timestamps.keys()=={"left"} and len(single.objects)>1 and not single.held_parts
        assert single.cross_covariance[("fixture","table")].shape==(6,4)
        assert any(np.any(block) for block in single.cross_covariance.values())
        empty=scene.measure([],fit,999)
        assert not np.any(empty.unobserved_region["p_free"])          # no pixels, no free space
        assert empty.gripper_aperture_m is None and empty.empty_hand_probability is None
        assert np.any(np.array(single.unobserved_region["p_free"])>0)  # one view can certify bare table
        payload=single.to_dict()
        assert all(0<=o["existence_probability"]<=1 for o in payload["objects"])
        assert payload["reference_time"]==max(payload["timestamps"].values())
        assert empty.reference_time is None and empty.to_dict()["reference_time"] is None
        assert payload["table"]["normal"][2] > 0
        assert any(o["type_id"]=="fixture" for o in payload["objects"])
        assert all("pose_modes" in o for o in payload["objects"])
        # Same placement ID, two independently placed fixtures. Geometry must follow current pixels.
        modes={}; pixels={}
        for f in first:
            modes[f.view],pixels[f.view]=scene.measurement_factors(f,scene.kp.maps(f.rgb),fit)
        for dx in (0.,.03):
            F=contact_pose(fit.plane,scene.fixture0+[dx,0.,0.])
            xyz=scene.local@F[:3,:3].T+F[:3,3]
            for v,m in modes.items():
                uv,_=project_points(xyz,m.T,m.K)
                pixels[v]=(uv,np.full(len(uv),.99),None)
            moved,_,_=scene.track_fixture(123,fit,modes,pixels)
            np.testing.assert_allclose(moved[:3,3],F[:3,3],atol=.001)
        mixed=next(synthetic_frames("isaac",1,"bolt_and_nut_to_fixture"))[1]
        fresh=scene.measure(mixed,fit,1000)
        for kind,group in (("nut","D6"),("washer","O(2)")):
            item=max((o for o in fresh.objects if o.type_id==kind),key=lambda o:o.existence_probability)
            assert item.symmetry_modes.group==group and item.symmetry_modes.axis==(0,0,1)
            if kind=="washer":
                axis=np.r_[np.zeros(3),item.pose.rot_matrix()[:,2]]
                assert np.linalg.norm(item.pose_covariance@axis)<1e-7*np.linalg.norm(item.pose_covariance)
    finally:
        scene.close()


def test_moving_hand_transform_with_asynchronous_cameras(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "contestant_pack/reality-check-practice/engine"))
    scene = MultiCamPerception(ROOT / "out/perception_models", ROOT / "assets/official")
    try:
        frames = list(islice(synthetic_frames("isaac", 0), 2))
        first, second = frames[0][1], frames[1][1]
        wrist = next(f for f in second if f.view == "wrist")
        bundle = [f for f in first if f.view in ("left", "right")] + [wrist]
        Href, centre, _size, aperture = hand_state(scene, wrist)
        Hbefore, _, _, _ = hand_state(scene, next(f for f in first if f.view == "wrist"))
        assert np.linalg.norm(Href[:3, 3]) > 0.1
        assert not np.allclose(Hbefore, Href)

        truth = {}
        for view in ("left", "right"):
            with np.load(ROOT / "out/perception_isaac" / f"bolt_to_tray_0_0_{view}.npz") as f:
                truth[view] = f["T_wc"].copy()
        calibration = SimpleNamespace(
            side=truth,
            plane=np.array([0.0, 0.0, 0.0006]),
            covariance=np.eye(15) * 1e-6,
            fixtures={},
        )
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_matrix()
        pose[:3, 3] = centre
        covariance = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
        zeros = np.zeros((6, 6))
        mode = {
            "pose": pose.tolist(),
            "covariance": covariance.tolist(),
            "shared_covariance": zeros.tolist(),
            "shared_jacobian": np.zeros((6, 15)).tolist(),
            "label": "direct",
            "weight": 0.5,
        }
        # A second, equally weighted mode 20 cm from the pads: conditioning every mode on the pad
        # volume must leave it with negligible weight.
        far = pose.copy(); far[:3, 3] += [0.2, 0.0, 0.0]
        distant = dict(mode, pose=far.tolist(), label="flip")
        raw = {
            "object_type": "bolt",
            "class": "bolt_m30x100",
            "T_world_object": pose.tolist(),
            "covariance": covariance.tolist(),
            "shared_jacobian": np.zeros((6, 15)).tolist(),
            "pose_modes": [mode, distant],
            "area_px": 100.0,
            "converged": True,
            "raw_existence": 0.37,
            "existence_probability": 0.37,
            "assignment": {"wrist": 0},
            "class_distribution": {"bolt_m30x100": 1.0},
            "views": ["wrist"],
            "symmetry_modes": {"axis": [1, 0, 0], "group": "C6"},
        }
        captured = {}

        def fake_estimate(modes, plane, calibration_covariance, held_centre=None):
            if held_centre is None:
                return []
            captured["modes"] = modes
            captured["held_centre"] = held_centre.copy()
            return [deepcopy(raw)]

        monkeypatch.setattr(scene.objects, "estimate", fake_estimate)
        def fixture_result(*args):
            Fjac = np.zeros((6, 15))
            Fjac[2, 14] = 1.0
            return np.eye(4), np.eye(6) * 1e-6, Fjac

        monkeypatch.setattr(scene, "track_fixture", fixture_result)
        measured = scene.measure(bundle, calibration, 77)

        assert np.allclose(captured["held_centre"], centre)
        assert captured["modes"]["left"].shared_rotation is not None
        assert captured["modes"]["right"].shared_rotation is not None
        D = Href @ np.linalg.inv(Hbefore)
        np.testing.assert_allclose(captured["modes"]["left"].T, D @ truth["left"])
        np.testing.assert_allclose(captured["modes"]["left"].shared_rotation, D[:3, :3])
        held_objects = [o for o in measured.objects if o.type_id == "bolt"]
        assert len(held_objects) == 1
        assert 0 < held_objects[0].existence_probability < 1
        assert len(measured.held_parts) == 1
        # One joint posterior at the serialized boundary: hand alternatives, their probability, and
        # the explicit empty hand.
        assert measured.empty_hand_probability + measured.held_parts[0].probability == pytest.approx(1.0)
        assert held_objects[0].existence_probability == pytest.approx(measured.held_parts[0].probability)
        assert all(m["support"] == "hand" for m in held_objects[0].pose_modes)
        assert held_objects[0].pose_modes[0]["weight"] > 0.999
        np.testing.assert_allclose(Href @ np.asarray(measured.held_parts[0].pose_modes[0]["pose"]), pose, atol=1e-7)
        recovered = Href @ measured.held_parts[0].T_hand_object
        np.testing.assert_allclose(recovered, held_objects[0].pose.to_matrix(), atol=1e-7)
        assert measured.reference_time == wrist.timestamp
        assert measured.gripper_aperture_m == pytest.approx(aperture)
        cross = measured.cross_covariance[("fixture", "table")]
        assert cross[2, 3] == pytest.approx(-calibration.covariance[14, 14])
        payload = measured.to_dict()
        assert payload["table"]["offset"] < 0
        assert payload["table"]["covariance"][3][3] > 0
        serialized_cross = next(c for c in payload["cross_covariance"] if (c["a"], c["b"]) == ("fixture", "table"))
        assert serialized_cross["covariance"][2][3] == pytest.approx(-calibration.covariance[14, 14])
        np.testing.assert_allclose(
            np.asarray(payload["held_parts"][0]["T_hand_object"]),
            measured.held_parts[0].T_hand_object,
        )
        np.testing.assert_allclose(
            Href @ np.asarray(payload["held_parts"][0]["T_hand_object"]),
            pose,
            atol=1e-7,
        )
        payload = json.loads(json.dumps(payload, allow_nan=False))
        bolt = next(o for o in payload["objects"] if o["type_id"] == "bolt")
        assert payload["empty_hand_probability"] + payload["held_parts"][0]["probability"] == pytest.approx(1.0)
        assert payload["held_parts"][0]["object_id"] == bolt["id"]
        assert [m["support"] for m in bolt["pose_modes"]] == ["hand", "hand"]
        assert len(payload["held_parts"][0]["pose_modes"]) == 2 and payload["reference_time"] == wrist.timestamp
    finally:
        scene.close()


def test_multicam_perception_rejects_legacy_rig_constructor():
    with pytest.raises(TypeError):
        MultiCamPerception(rig=object())
