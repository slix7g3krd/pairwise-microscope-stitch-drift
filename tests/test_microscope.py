import pytest
import imaging.microscope as mod

CASES = [
    ("stage_timestamp_align", (1,)),
    ("adaptive_focus_layer", (1,)),
    ("shared_flatfield", (1,)),
    ("drift_online_estimate", (1,)),
    ("seam_multiband_blend", (1,)),
    ("overlap_consistency_check", (1,)),
    ("load_microscope", (1,)),
    ("move_stage", (1,)),
    ("stitch_tiles", (1,)),
    ("present_microscope", (1,)),
    ("validate_microscope", (1,)),
    ("metrics_microscope", (1,)),
    ("audit_microscope", (1,)),
    ("fallback_microscope", (1,)),
    ("determinism_microscope", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
