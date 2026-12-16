"""Human mesh recovery: SMPL-X fitted to 2D keypoints of an image with a pose prior (docs/hmr_plan.md).

    body.py     SMPL-X (body joints, hands at their mean pose), its 25 OpenPose joints, ViTPose -> OpenPose
    camera.py   the perspective camera and the initial translation (CLIFF's crop camera, the torso length)
    priors.py   the pose priors of the body stage: none, DPoser (score distillation), RSGM (the same on SO(3)^J)
    fit.py      the two stages of SMPLify as DPoser runs them on EHF (their run/tester/body/smplify.py)
    ehf.py      the EHF data, the initializations of the protocols and the metrics
"""
