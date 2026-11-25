import pytest
import game.rts_formation as mod

CASES = [
    ("rect_selection_snapshot", (1,)),
    ("path_result_generation", (1,)),
    ("formation_slot_assign", (1,)),
    ("command_queue_idempotent", (1,)),
    ("tick_resync", (1,)),
    ("unit_handle_reclaim", (1,)),
    ("load_map_rts", (1,)),
    ("issue_move", (1,)),
    ("step_units", (1,)),
    ("present_rts", (1,)),
    ("validate_rts", (1,)),
    ("metrics_rts", (1,)),
    ("audit_rts", (1,)),
    ("fallback_rts", (1,)),
    ("determinism_rts", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
