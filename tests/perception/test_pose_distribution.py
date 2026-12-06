import cv2
from copy import deepcopy

import numpy as np
import pytest
from types import SimpleNamespace
from scipy.spatial.transform import Rotation

from brain.perception.association import partition
from brain.perception.held_target import detect_target, faces
from brain.perception.joint_pose import JointPose
from brain.perception.keypoint_observations import PARTS
from brain.perception import pose_distribution
from brain.perception.exposure import stored_intrinsics
from brain.perception.keypoint_observations import heatmap_pixels
from brain.perception.pose_distribution import calibrate_object, mode_logpdf
from brain.perception.online_calibration import project_points
from brain.perception.visibility import table_field
from scripts.perception_round5_eval import conformal

# Field slopes follow visibility.design: free = [1, 6 own-emptiness hinges, 6 neighbour hinges, heat,
# neighbour heat, footprint, unseen neighbours]; occupied = [1, footprint, undetected, heat, emptiness, unseen].
MODEL={"scales":{"all":[1.,1.],"nut/1/direct":[2.,3.]},"tail":{"all":[1.5,1.5]},"existence":[.2,1.,-.5],
       "axis_sets":{"grasp":{"all":1.},"insertion":{"all":1.}},
       "field":{"prior":.01,"knots":[1.,2.,3.,4.,5.],"free":[8.,-3.,*[0.]*5,*[0.]*6,0.,0.,0.,0.],
                "occupied":[-4.,1.,1.,.5,.1,0.]}}


def test_competing_associations_preserve_clutter_and_fractional_existence():
    # Unnormalized partitions: clutter=1, L=2, R=3, L+R=6, stereo=7.
    l,r=("left",0),("right",0)
    p,path=partition({(l,):np.log(2.),(r,):np.log(3.),(l,r):np.log(7.)},[l,r])
    np.testing.assert_allclose([p[(l,)],p[(r,)],p[(l,r)]],[8/19,9/19,7/19])
    assert path==((l,r),)


def test_quotient_density_ignores_spin_alias_and_preserves_shared_covariance():
    P=np.eye(4); V=np.diag([1e-6]*3+[.05]*3); shared=V*.5
    m=dict(pose=P.tolist(),covariance=V.tolist(),shared_covariance=shared.tolist(),weight=1.,label="direct")
    obj=dict(views=["left"],object_type="nut",pose_modes=[m],raw_existence=.3,existence_probability=.3)
    calibrate_object(obj,MODEL)
    # Scale and tail act on local error only; the shared calibration part is not inflated twice.
    np.testing.assert_allclose(obj["pose_covariance"],shared+(V-shared)*np.repeat([2.,3.],3)*1.5)
    truth=P.copy();truth[:3,:3]=Rotation.from_euler("z",60,degrees=True).as_matrix()
    assert mode_logpdf(m,"nut",P[None])[0]==pytest.approx(mode_logpdf(m,"nut",truth[None])[0],abs=1e-10)
    truth[:3,:3]=Rotation.from_euler("y",90,degrees=True).as_matrix()   # 90 deg from every D6 element
    assert mode_logpdf(m,"nut",truth[None])[0]<mode_logpdf(m,"nut",P[None])[0]-5
    # A half turn about a hex mirror axis is the same nut (D6), and a washer's axis has no sign.
    truth[:3,:3]=Rotation.from_euler("y",180,degrees=True).as_matrix()
    assert mode_logpdf(m,"nut",truth[None])[0]==pytest.approx(mode_logpdf(m,"nut",P[None])[0],abs=1e-10)
    assert mode_logpdf(m,"washer",truth[None])[0]==pytest.approx(mode_logpdf(m,"washer",P[None])[0],abs=1e-10)


def test_missing_calibration_raises_instead_of_defaulting(monkeypatch, tmp_path):
    m=dict(pose=np.eye(4).tolist(),covariance=np.eye(6).tolist(),shared_covariance=np.zeros((6,6)).tolist(),
           weight=1.,label="direct")
    obj=dict(views=["left"],object_type="bolt",pose_modes=[m],raw_existence=.3)
    with pytest.raises(KeyError):
        calibrate_object(deepcopy(obj),{k:v for k,v in MODEL.items() if k!="tail"})
    with pytest.raises(KeyError):
        calibrate_object(deepcopy(obj),dict(MODEL,scales={"nut":[1.,1.]}))  # no pooled cell to fall back on
    monkeypatch.setattr(pose_distribution,"MODEL",tmp_path/"absent.json")
    monkeypatch.setattr(pose_distribution,"_installed",None)
    with pytest.raises(FileNotFoundError):
        pose_distribution.calibration()


def test_calibrated_existence_stays_a_probability():
    m=dict(pose=np.eye(4).tolist(),covariance=np.eye(6).tolist(),shared_covariance=np.zeros((6,6)).tolist(),
           weight=1.,label="direct")
    obj=dict(views=["left","right"],object_type="bolt",pose_modes=[m],raw_existence=.3,existence_probability=.3)
    calibrate_object(obj,MODEL)
    expected=1/(1+np.exp(-(.2+np.log(.3/.7)-.5*np.log(2))))
    assert obj["existence_probability"]==pytest.approx(expected)
    assert 0<obj["existence_probability"]<1


def test_conformal_rank_is_the_finite_sample_95_percent_order_statistic():
    assert conformal(list(range(18))) is None                    # 18 groups: no finite 95% radius
    assert conformal(list(range(1,20)))==19                      # 19 groups: the maximum
    assert conformal(list(range(1,40)))==38                      # 39 groups: first rank below the maximum
    assert conformal(list(range(1,60)))==57


def test_pixel_conventions_at_ingestion():
    # Stride-4 cell 0 covers OpenCV pixels 0..3, centred at 1.5.
    np.testing.assert_allclose(heatmap_pixels(np.array([0]),np.array([0]),np.zeros((1,2))),[[1.5,1.5]])
    K=np.array([[346.5,0,320.],[0,346.5,180.],[0,0,1.]])
    np.testing.assert_allclose(stored_intrinsics({"K":K})[:2,2],[319.5,179.5])          # legacy Kit, pixel edges
    mujoco=K.copy(); mujoco[:2,2]=[319.5,179.5]
    np.testing.assert_allclose(stored_intrinsics({"K":mujoco}),mujoco)                    # MuJoCo, pixel centres
    np.testing.assert_allclose(stored_intrinsics({"K":K,"pixel_origin":"opencv_centre"}),K)
    with pytest.raises(ValueError):
        stored_intrinsics({"K":K+[[0,0,1.],[0,0,0],[0,0,0]]})


def test_missed_obstacle_is_never_called_free():
    # Two cells, both with a catalogue part that no detector retained (miss likelihood high).
    base=dict(occupied=np.zeros(2),undetected=np.full(2,.01),heat=np.zeros(2),heat_neighbours=np.zeros(2),
              emptiness_neighbours=np.zeros(2),unseen_neighbours=np.zeros(2))
    hidden=table_field(dict(base,emptiness=np.array([np.inf,np.inf])),MODEL)
    assert np.all(hidden["p_free"]==0)                           # no view sees the cell whole
    seen=table_field(dict(base,emptiness=np.array([400.,3.])),MODEL)
    assert seen["p_free"][0]<.01                                 # pixels are not bare table
    assert seen["p_free"][1]>.5                                  # pixels are bare table
    # The detector's miss likelihood is not a feature of the free stage: it only splits the rest
    # between occupied and unknown, and never creates or removes free mass.
    lower=table_field(dict(base,undetected=np.full(2,1e-6),emptiness=np.array([400.,3.])),MODEL)
    np.testing.assert_array_equal(lower["p_free"],seen["p_free"])
    assert np.all(lower["p_occupied"]<seen["p_occupied"])
    np.testing.assert_allclose(seen["p_occupied"]+seen["p_free"]+seen["p_unknown"],1.)


def test_printed_corner_order_matches_detector():
    img=np.full((360,640,3),255,np.uint8)
    tag=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),3,120)
    img[100:220,200:320]=tag[:,:,None]
    [(xyz,uv)]=detect_target(img,faces())
    np.testing.assert_array_equal(xyz,faces()[3])
    # Black pixels 200..319 span OpenCV coordinates 199.5..319.5 (pixel centres at integers).
    np.testing.assert_allclose(uv,[[199.5,99.5],[319.5,99.5],[319.5,219.5],[199.5,219.5]],atol=.05)


def test_target_corners_are_unbiased_in_opencv_pixels():
    """Supersampled, blurred, noisy markers with exact corners. Saddle refinement is 0.2 px inside;
    AprilTag refinement is offset by about 0.4 px. Either would bias every camera pose."""
    rng=np.random.default_rng(3); ss=8
    tag=np.pad(cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),2,600),
               120,constant_values=255)
    src=np.float32([[119.5,119.5],[719.5,119.5],[719.5,719.5],[119.5,719.5]])
    errors=[]
    for trial in range(30):
        side=rng.uniform(20,70); centre=rng.uniform([150,100],[490,260]); a=rng.uniform(0,2*np.pi)
        R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        dst=(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*side/2@R.T)*(1+rng.normal(0,.1,(4,2)))+centre
        big=cv2.warpPerspective(tag,cv2.getPerspectiveTransform(src,np.float32(dst*ss)),(640*ss,360*ss),
                                flags=cv2.INTER_LINEAR,borderValue=200)
        img=cv2.GaussianBlur(cv2.resize(big,(640,360),interpolation=cv2.INTER_AREA),(0,0),trial%3*.6+1e-3)
        img=np.clip(img+rng.normal(0,2,img.shape),0,255).astype(np.uint8)
        found=detect_target(np.repeat(img[:,:,None],3,axis=2),{2:np.zeros((4,3))})
        if not found: continue
        truth=(dst*ss+.5)/ss-.5  # INTER_AREA maps supersampled OpenCV x to (x+.5)/ss-.5
        outward=(truth-truth.mean(0))/np.linalg.norm(truth-truth.mean(0),axis=1,keepdims=True)
        e=found[0][1]-truth
        errors.append(np.c_[e,(e*outward).sum(1)])
    errors=np.concatenate(errors)
    assert len(errors)>=100
    assert np.all(abs(errors.mean(0))<.03)
    assert np.sqrt(np.mean(errors[:,:2]**2))<.2


def test_joint_pose_publishes_fractional_existence_before_recalibration(monkeypatch):
    est = JointPose.__new__(JointPose)
    name = "nut_m16"
    vertices = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.005, 0.005)])
    est.cad = {name: (vertices, {"kind": "nut"})}
    camera = np.eye(4)
    camera[:3, 3] = [0.0, 0.0, 1.0]
    reg = np.zeros((1, 9))
    reg[0, 7] = 1.0
    modes = {"left": SimpleNamespace(T=camera, reg=reg)}
    X = np.array([0.0, 0.0, 0.3])
    onehot_nut = np.zeros(len(PARTS))
    onehot_nut[PARTS.index(name)] = 1.0
    monkeypatch.setattr(est, "associate", lambda *args: [({"left": 0}, 0.37, onehot_nut, X)])

    fitted_pose = np.eye(4)
    fitted_pose[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
    fitted_pose[:3, 3] = X

    def fake_fit(*args):
        return {
            "pose": fitted_pose.copy(),
            "covariance": np.eye(6),
            "shared_covariance": np.zeros((6, 6)),
            "shared_jacobian": np.zeros((6, 15)),
            "log_mass": 0.0,
            "area_px": 10.0,
            "converged": True,
        }

    monkeypatch.setattr(est, "_fit_mode", fake_fit)
    o = est.estimate(modes, np.zeros(3), np.eye(15))[0]
    assert o["existence_probability"] == pytest.approx(0.37)
    # Every distinct start is one mixture component; the weights are a probability vector.
    assert sum(m["weight"] for m in o["pose_modes"]) == pytest.approx(1.0)



def test_free_evidence_certifies_the_column_not_just_the_plane_point():
    """An oblique view can see the table under a lying bolt. A cell counts as seen empty only if its
    plane points and the points above it up to the tallest part all look like table."""
    from brain.perception.visibility import surface_evidence, table_grid
    est=SimpleNamespace(table_size=np.array([.2,.2]),table_xy=np.zeros(2),table_yaw=0.,scene_height=.1,
                        cad={"x":(np.array([[0,0,0],[.02,.02,.02]]),None)},
                        detected_probability=lambda X,m,size:np.zeros(len(X)))
    grid=table_grid(est,np.zeros(3))
    T=np.eye(4); T[:3,:3]=Rotation.from_euler("x",145,degrees=True).as_matrix(); T[:3,3]=[0,.45,.6]
    K=np.array([[900.,0,319.5],[0,900.,179.5],[0,0,1]])
    rgb=np.full((360,640,3),60,np.uint8)+np.random.default_rng(0).integers(0,5,(360,640,3)).astype(np.uint8)
    cell=len(grid["xyz"])//2+grid["shape"][1]//2              # a cell near the middle
    top=grid["points"][cell]+[0,0,est.scene_height]
    uv,_=project_points(top,T,K)
    for u,v in np.rint(uv).astype(int):
        rgb[max(v-2,0):v+3,max(u-2,0):u+3]=220                  # a bright part where the column top projects
    m=SimpleNamespace(K=K,T=T,occluder=np.zeros((360,640)),heat=np.zeros((90,160)),threshold=-np.inf)
    E=surface_evidence(est,{"left":rgb},{"left":m},grid)["E"][:,0]
    assert np.isfinite(E[cell]) and E[cell]>100                 # the plane points alone look like table
    assert np.median(E[np.isfinite(E)])<30


def test_rodrigues_and_log_so3_match_scipy():
    from brain.perception.online_calibration import log_so3, rodrigues

    rng = np.random.default_rng(7)
    axes = np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(20, 3))])
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    for ax in axes:
        for th in (0.0, 1e-10, 1e-7, 1e-5, 0.05, 1.2, np.pi - 1e-4, np.pi - 1e-8, np.pi):
            rv = ax * th
            R_ref = Rotation.from_rotvec(rv).as_matrix()
            np.testing.assert_allclose(rodrigues(rv), R_ref, atol=1e-12)
            rv_got = log_so3(R_ref)
            np.testing.assert_allclose(rodrigues(rv_got), R_ref, atol=1e-11)
            if abs(th - np.pi) > 1e-12:
                np.testing.assert_allclose(rv_got, Rotation.from_matrix(R_ref).as_rotvec(), atol=1e-10)


def test_tracker_release_only_gravity_projection(monkeypatch):
    """Static gravity projection runs only on just_released, never on stationary missed frames."""
    from brain.perception.tracker import Track, UnifiedObjectTracker
    import brain.perception.tracker as trk_mod

    monkeypatch.setattr(trk_mod, "scene_miss_likelihood", lambda *a, **kw: (0.9, 1))
    monkeypatch.setattr(trk_mod, "jaw_width_llr", lambda *a, **kw: -5.0)
    monkeypatch.setattr(trk_mod, "pad_contact_geometry", lambda *a, **kw: {"min_dist_3d_m": 0.25, "cad_width_m": 0.024})
    monkeypatch.setattr(trk_mod, "stall_gap_llr", lambda *a, **kw: (-5.0, 0.0))

    tracker = UnifiedObjectTracker()
    T_air = np.eye(4)
    T_air[:3, 3] = [0.50, 0.0, 0.20]
    verts = np.array([[x, y, z] for x in (-0.018, 0.018) for y in (-0.018, 0.018) for z in (-0.011, 0.011)])
    cad = {"nut_m24": (verts, {"kind": "nut"})}
    ws = {"plane_normal": np.array([0.0, 0.0, 1.0]), "plane_offset": 0.0, "x": (0.2, 0.9), "y": (-0.6, 0.6), "z": (-0.1, 0.6)}

    # 1. Stationary missed frame with prev_held=0.0 must NOT snap static_pose down to z_rest.
    tracker.tracks["t1"] = Track(
        id="t1", class_distribution={"nut_m24": 1.0}, map_class="nut_m24",
        existence=0.95, existence_logit=3.0, held_prob=0.1,
        static_pose=T_air.copy(), static_local_cov=np.eye(6) * 1e-4,
        static_shared_cov=np.zeros((6, 6)), confirmed=True,
    )
    tracker.update(detections=[], hand_state=None, cad_by_class=cad, modes={}, workspace_bounds=ws)
    assert tracker.tracks["t1"].static_pose[2, 3] == pytest.approx(0.20, abs=1e-6)

    # 2. Genuine release (prev_held >= 0.5 -> held_prob < 0.5) drops static_pose to CAD half-height z_rest=0.011.
    tracker.tracks["t1"].held_prob = 0.9
    tracker.tracks["t1"].hand_pose = np.eye(4)
    H_rel = np.eye(4)
    H_rel[:3, 3] = [0.50, 0.0, 0.20]
    hs = {"H": H_rel, "pad_centre": np.array([0.50, 0.0, 0.20]), "pad_size": np.array([0.02, 0.02, 0.02]), "aperture": 0.08}
    tracker.update(detections=[], hand_state=hs, cad_by_class=cad, modes={}, workspace_bounds=ws)
    assert tracker.tracks["t1"].static_pose[2, 3] == pytest.approx(0.011, abs=1e-5)
    assert tracker.tracks["t1"].static_local_cov[0, 0] > 0.001


def test_measure_held_pose_prior_regularizer_rejects_flipped_net_mode(monkeypatch):
    """Multi-start held refinement scales sigma_net by 1/1.96 and scores the transition prior."""
    from brain.perception.joint_multicam_fusion import MultiCamPerception
    import brain.perception.grasp_manifold as gm
    import brain.perception.tracker_model as tm

    perc = object.__new__(MultiCamPerception)
    T_pr = np.eye(4)
    T_pr[:3, :3] = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
    T_pr[:3, 3] = [0.0, 0.0, 0.14]
    T_net = np.eye(4)
    T_net[:3, :3] = Rotation.from_euler("y", 5.0, degrees=True).as_matrix()  # ~85 deg out of pad flip
    T_net[:3, 3] = [0.0, 0.0, 0.14]
    sigma_net = np.array([0.098, 0.098, 0.098, 0.0098, 0.0098, 0.0098], dtype=float)
    verts = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.02, 0.02) for z in (-0.012, 0.012)])
    perc.objects = SimpleNamespace(cad={"nut_m30": (verts, {"kind": "nut"})})
    perc._last_wrist_frame = SimpleNamespace(rgb=np.zeros((360, 640, 3), dtype=np.uint8), q=np.zeros(6), opening=0.35, view="wrist")
    perc._last_held_maps = object()
    perc._last_occluders = {"wrist": np.zeros((360, 640), dtype=np.float32)}
    perc._held_kp = object()
    perc._held_net = SimpleNamespace(infer=lambda rgb, opening, kind: {
        "T_hand_object": T_net.copy(),
        "sigma": sigma_net.copy(),
        "direction": 1,
        "direction_prob": 0.9,
        "flip": 1,
        "flip_prob": 0.9,
    })
    perc.ref = SimpleNamespace(
        set_joints=lambda q, op: None,
        camera=lambda v: (np.eye(3), np.eye(4)),
        model=SimpleNamespace(geom=lambda name: SimpleNamespace(size=np.array([0.01, 0.01, 0.01]))),
    )

    monkeypatch.setattr(gm, "hand_state", lambda ref: (np.eye(4), np.array([0.0, 0.0, 0.14]), 0.046))
    monkeypatch.setattr(gm, "make_evidence", lambda *a, **kw: SimpleNamespace(T=np.eye(4), K=np.eye(3)))
    refine_sigmas = []

    def fake_refine(_verts, T_init, *_a, **_kw):
        refine_sigmas.append(np.asarray(_a[2], dtype=float).copy())
        return {
            "T_hand_object": np.asarray(T_init, dtype=float).copy(),
            "covariance": np.diag([1e-3] * 6),
            "evidence_information": np.zeros((6, 6), dtype=float),
        }

    monkeypatch.setattr(gm, "refine_held_pose", fake_refine)
    monkeypatch.setattr(gm, "view_score", lambda *a, **kw: -2.0)
    monkeypatch.setattr(tm, "load_tracker_model", lambda *a, **kw: {})
    monkeypatch.setattr(tm, "pad_contact_geometry", lambda *a, **kw: {"cad_width_m": 0.046, "min_dim_m": 0.025})
    monkeypatch.setattr(tm, "jaw_width_llr", lambda *a, **kw: 5.0)

    out = perc.measure_held_pose("nut_m30", "nut", T_hand_prior=T_pr, C_hand_prior=np.diag([0.02**2] * 3 + [0.03**2] * 3))
    assert out is not None
    # First refine receives 1-sigma sigma_net / 1.96 (95% -> 1-sigma)
    np.testing.assert_allclose(refine_sigmas[0], sigma_net / 1.96, atol=1e-9)
    # Second refine uses intrinsic wrist-contour measurement width, NOT inflated C_hand_prior (0.02 m)
    assert np.all(refine_sigmas[1][3:] <= 0.006)
    # Posterior chooses continuous T_pr over 85 deg flipped T_net under equal likelihood
    np.testing.assert_allclose(out["T_hand_object"][:3, :3], T_pr[:3, :3], atol=1e-6)
    # With zero wrist evidence, fit_prior must NOT feed back a tight covariance to the tracker
    assert out["from_prior"] is True
    sd_out = np.sqrt(np.diag(out["covariance"]))
    assert np.all(sd_out[:3] >= 0.24)
    assert np.all(sd_out[3:] >= 0.024)
