from pathlib import Path

import numpy as np
import pytest

from brain.perception.arm_reference import ArmReference
from brain.perception.landmark_likelihood import LandmarkNoise
from brain.perception.multicam_fusion import plane_coefficients
from brain.perception.online_calibration import inverse_information
from scripts.modal_perception_joint_eval import matches
from scripts.modal_perception_rgb_eval import bag_frames

ROOT = Path(__file__).resolve().parents[2]


def test_information_has_squared_length_units():
    J=np.array([[3.,1.],[0.,4.],[2.,0.]])
    C,_=inverse_information(J)
    np.testing.assert_allclose(J.T@J@C,np.eye(2),atol=1e-12)
    with pytest.raises(ValueError,match="unobservable"):
        inverse_information(np.ones((2,2)))


def test_normalized_plane_correlations():
    p=np.array([.2,-.1,.31])
    _,J=plane_coefficients(p)
    def coefficients(x):
        a,b,h=x
        return np.r_[-a,-b,1.,-h]/np.sqrt(1+a*a+b*b)
    numeric=np.stack([(coefficients(p+v)-coefficients(p-v))/2e-6 for v in 1e-6*np.eye(3)],axis=1)
    np.testing.assert_allclose(J,numeric,atol=1e-9)


def test_miss_density_bounds_residual_not_just_responsibility():
    n=LandmarkNoise(0.,1.,2.,4.)
    delta=np.array([[1e3,0.],[1e7,0.]])
    score=np.full(2,.5)
    r,p=n.residual(delta,score,np.ones(2,bool),640*360)
    peak=n.terms(score,np.zeros(2),640*360)[1]
    np.testing.assert_allclose(np.square(r).sum(1),2*np.logaddexp(0,peak),rtol=1e-8)
    assert p.max()<1e-8


def test_aperture_matches_pad_geometry(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"contestant_pack/reality-check-practice/engine"))
    ref=ArmReference()
    try:
        measured=[]
        for value in (0.,.5,1.):
            ref.set_joints(np.zeros(6),value)
            measured.append(ref.aperture)
        assert measured[0]<1e-4 and .04<measured[1]<.09 and .12<measured[2]<.15
        for bad in (None, np.nan,-.01,1.01):
            with pytest.raises(ValueError):ref.set_joints(np.zeros(6),bad)
    finally:ref.close()


def test_real_exposure_loader_uses_three_native_headers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"contestant_pack/reality-check-practice/engine"))
    _,frames=list(bag_frames(87,None,3))[1]
    # Native records: middle capture, shoulder interpolated between bracketing encoder headers.
    np.testing.assert_allclose([f.timestamp for f in frames],[1795856133.188922,1795856133.193782,1795856133.199873],
                               rtol=0,atol=1e-6)
    np.testing.assert_allclose([f.q[0] for f in frames],[-2.79686457,-2.79852599,-2.80070028],rtol=0,atol=1e-7)


def test_count_drops_not_just_coverage_of_matches():
    truth=np.tile(np.eye(4),(3,1,1));truth[:,0,3]=[0.,.1,.2]
    names=np.array(["bolt_m16x50"]*3)
    objects=[{"class":names[0],"T_world_object":P} for P in truth[:2]]
    found=matches(objects,names,truth)
    assert len(names)-len(found)==1
    objects[1]["T_world_object"]=truth[1].copy()
    objects[1]["T_world_object"][0,3]+=1.
    assert len(names)-len(matches(objects,names,truth))==2
