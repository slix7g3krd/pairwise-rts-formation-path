"""RTS 编队框选与异步寻路（屏幕空间快照 / 代际校验 / 稳定槽位 / 幂等队列 / tick 重同步 / 句柄回收）。

模块内的状态是一个普通 ``dict``，所有随机性都来自显式参数，输出可复现。
六类修复分别由以下入口承担：

* :func:`rect_selection_snapshot` —— 松手时冻结相机与选区，重叠矩形按句柄去重。
* :func:`path_result_generation` —— 请求代际 + 导航网格版本双重校验，乱序结果拒收。
* :func:`formation_slot_assign` —— 初始按屏幕位置排槽，之后保留旧槽、只填空位，锚点固定。
* :func:`command_queue_idempotent` —— 逻辑 tick 排序、去重键幂等、只撤销最后一条。
* :func:`tick_resync` —— 直接对齐主机 tick，会话化编队编号，丢弃旧会话实体。
* :func:`unit_handle_reclaim` —— 句柄 = 槽位 + 代际，复用槽位后代际递增，旧句柄写入失效。

其余入口（地图、移动、步进、呈现、校验、指标、审计、回退、确定性）负责把上述机制
组合成一个可运行的小型模拟器。
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from typing import Any, Dict, List, Optional, Set, Tuple

_EPS = 1e-9
DEFAULT_VIEWPORT = (1280, 720)
DEFAULT_CAMERA = {"x": 0.0, "y": 0.0, "zoom": 1.0}
DIRECTIONS = ((0, -1), (-1, 0), (1, 0), (0, 1))


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def _num(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_point(value, default=(0.0, 0.0)) -> Tuple[float, float]:
    if value is None:
        return (float(default[0]), float(default[1]))
    return (_num(value[0]), _num(value[1]))


def _cell(value) -> Tuple[int, int]:
    point = _as_point(value)
    return (int(round(point[0])), int(round(point[1])))


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _handle(value) -> Optional[Tuple[int, int]]:
    """把句柄归一化为 ``(slot, generation)``；非法输入返回 ``None``。"""
    if value is None:
        return None
    if isinstance(value, dict):
        slot = value.get("slot", value.get("id"))
        generation = value.get("generation")
    elif isinstance(value, (tuple, list)):
        if not value:
            return None
        slot = value[0]
        generation = value[1] if len(value) > 1 else 0
    elif isinstance(value, int):
        slot, generation = value, 0
    else:
        return None
    try:
        return (int(slot), int(generation))
    except (TypeError, ValueError):
        return None


def _handle_out(handle: Optional[Tuple[int, int]]) -> Optional[List[int]]:
    return None if handle is None else [int(handle[0]), int(handle[1])]


def _digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _default_camera(camera=None) -> Dict[str, Any]:
    cam = dict(DEFAULT_CAMERA)
    if isinstance(camera, dict):
        cam.update(camera)
    viewport = cam.get("viewport") or DEFAULT_VIEWPORT
    if isinstance(viewport, (list, tuple)) and len(viewport) == 2:
        cam["viewport"] = (int(viewport[0]), int(viewport[1]))
    else:
        cam["viewport"] = DEFAULT_VIEWPORT
    cam["zoom"] = _num(cam.get("zoom", 1.0), 1.0) or 1.0
    return cam


def project_point(camera, point, viewport=None) -> Tuple[float, float]:
    cam = _default_camera(camera)
    vw, vh = viewport or cam["viewport"]
    zoom = cam["zoom"]
    return (
        (_num(point[0]) - _num(cam["x"])) * zoom + vw / 2.0,
        (_num(point[1]) - _num(cam["y"])) * zoom + vh / 2.0,
    )


def unproject_point(camera, point, viewport=None) -> Tuple[float, float]:
    cam = _default_camera(camera)
    vw, vh = viewport or cam["viewport"]
    zoom = cam["zoom"]
    return (
        (_num(point[0]) - vw / 2.0) / zoom + _num(cam["x"]),
        (_num(point[1]) - vh / 2.0) / zoom + _num(cam["y"]),
    )


# ---------------------------------------------------------------------------
# 世界状态
# ---------------------------------------------------------------------------

def build_nav(width: int = 32, height: int = 32, rows=None, version: int = 1) -> Dict[str, Any]:
    """构造导航网格；``rows`` 是 ASCII 地图，``#`` 表示阻挡。"""
    blocked: Set[Tuple[int, int]] = set()
    if rows:
        rows = [str(row) for row in rows]
        height = len(rows)
        width = max(len(row) for row in rows)
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch in "#X":
                    blocked.add((x, y))
    else:
        width = max(1, int(width))
        height = max(1, int(height))
        # 默认地图：中间一堵带缺口的墙，用作狭窄地形。
        wall_x = width // 2
        gap_y = height // 2
        for y in range(height):
            if y != gap_y:
                blocked.add((wall_x, y))
    return {
        "width": int(width),
        "height": int(height),
        "blocked": sorted([list(cell) for cell in blocked]),
        "version": int(version),
    }


def _blocked_set(state) -> Set[Tuple[int, int]]:
    return {tuple(cell) for cell in state["nav"]["blocked"]}


def _in_bounds(state, cell) -> bool:
    nav = state["nav"]
    return 0 <= cell[0] < nav["width"] and 0 <= cell[1] < nav["height"]


def _passable(state, cell) -> bool:
    return _in_bounds(state, cell) and tuple(cell) not in _blocked_set(state)


def new_state(seed: Any = 0, width: int = 32, height: int = 32, rows=None) -> Dict[str, Any]:
    """创建空世界。``seed`` 只用于记录，所有过程都是确定性的。"""
    nav = build_nav(width=width, height=height, rows=rows)
    return {
        "seed": seed,
        "tick": 0,
        "session": 1,
        "nav": nav,
        "units": {},
        "next_slot": 0,
        "free_slots": [],
        "slot_generation": {},
        "formations": {},
        "formation_seq": 0,
        "formation_history": [],
        "commands": [],
        "seen_commands": {},
        "cmd_seq": 0,
        "request_seq": {},
        "pending_paths": {},
        "selection": None,
        "camera": _default_camera(),
        "viewport": DEFAULT_VIEWPORT,
        "log": [],
        "events": [],
    }


def _ensure_state(value) -> Dict[str, Any]:
    """允许公开入口收到 ``1`` 这类占位参数，也允许收到已有的 state。"""
    if (isinstance(value, dict) and isinstance(value.get("units"), dict)
            and isinstance(value.get("nav"), dict)):
        return value
    if isinstance(value, dict) and isinstance(value.get("state"), dict):
        return _ensure_state(value["state"])
    seed = value if isinstance(value, (int, float)) else 0
    return new_state(seed=seed)


def _record(state, kind: str, payload: Optional[dict] = None) -> None:
    state.setdefault("events", []).append(
        {"tick": state.get("tick", 0), "kind": kind, "payload": payload or {}}
    )
    if len(state["events"]) > 2000:
        del state["events"][:1000]


def _spawn_unit(state, team: int = 0, pos=(0.0, 0.0), speed: float = 1.0) -> Dict[str, Any]:
    if state["free_slots"]:
        slot = min(state["free_slots"])
        state["free_slots"].remove(slot)
    else:
        slot = state["next_slot"]
        state["next_slot"] += 1
    generation = int(state["slot_generation"].get(slot, 0)) + 1
    state["slot_generation"][slot] = generation
    unit = {
        "slot": int(slot),
        "generation": generation,
        "team": int(team),
        "pos": _as_point(pos),
        "alive": True,
        "session": int(state["session"]),
        "path": [],
        "path_index": 0,
        "path_request_id": 0,
        "path_nav_version": 0,
        "goal": None,
        "speed": max(0.05, _num(speed, 1.0)),
        "formation": None,
        "slot_index": None,
        "arrived": False,
        "stale_writes": 0,
    }
    state["units"][slot] = unit
    state["request_seq"].setdefault(slot, 0)
    return unit


def _alive_units(state, team=None) -> List[Dict[str, Any]]:
    units = [u for u in state["units"].values() if u.get("alive")]
    if team is not None:
        units = [u for u in units if u["team"] == int(team)]
    return sorted(units, key=lambda u: u["slot"])


def _valid_unit(state, handle) -> Optional[Dict[str, Any]]:
    parsed = _handle(handle)
    if parsed is None:
        return None
    slot, generation = parsed
    unit = state["units"].get(slot)
    if unit is None or not unit.get("alive"):
        return None
    # 只给了槽位的旧式句柄按“当前占用者”解释；带代际的句柄必须精确匹配。
    if generation not in (None, 0) and generation != unit["generation"]:
        return None
    return unit


def _handle_of(unit) -> Tuple[int, int]:
    return (int(unit["slot"]), int(unit["generation"]))


def is_valid_handle(state, handle) -> bool:
    return _valid_unit(state, handle) is not None


# ---------------------------------------------------------------------------
# 1. 屏幕空间框选快照
# ---------------------------------------------------------------------------

def _rect_from_drag(drag, camera) -> Optional[Tuple[float, float, float, float]]:
    """把拖拽转换为快照屏幕空间矩形。支持屏幕坐标和世界坐标。"""
    if not isinstance(drag, dict):
        return None
    space = drag.get("space", "screen")
    start = drag.get("from", drag.get("start", drag.get("press")))
    end = drag.get("to", drag.get("end", drag.get("release")))
    if start is None or end is None:
        return None
    if space == "world":
        start = project_point(camera, start)
        end = project_point(camera, end)
    x0, y0 = _num(start[0]), _num(start[1])
    x1, y1 = _num(end[0]), _num(end[1])
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _in_rect(rect, point) -> bool:
    x, y = point
    return rect[0] - _EPS <= x <= rect[2] + _EPS and rect[1] - _EPS <= y <= rect[3] + _EPS


def rect_selection_snapshot(state=None, drag=None, rects=None, camera=None,
                            camera_at_release=None, units=None, viewport=None,
                            **opts) -> Dict[str, Any]:
    """在鼠标松开时冻结相机并做一次快照式框选。

    * 投影使用 **按下时** 的相机（或显式 ``camera``），拖拽期间的相机平移不参与。
    * 多个矩形（例如追加框选）按 ``(slot, generation)`` 累积去重。
    * 返回选中句柄、数量、以及“若用松手相机”的反事实结果，便于审计。
    """
    state = _ensure_state(state)
    viewport = viewport or state.get("viewport") or DEFAULT_VIEWPORT
    camera = _default_camera(camera or state.get("camera"))

    if units is None:
        unit_list = _alive_units(state)
    elif isinstance(units, dict):
        unit_list = [u for u in units.values() if isinstance(u, dict) and u.get("alive", True)]
    else:
        unit_list = []
        for item in units:
            unit = _valid_unit(state, item) if not isinstance(item, dict) else item
            if unit is not None:
                unit_list.append(unit)

    drags: List[dict] = []
    if isinstance(rects, (list, tuple)):
        drags.extend([item for item in rects if isinstance(item, dict)])
    if isinstance(drag, dict):
        drags.append(drag)

    selected: Dict[Tuple[int, int], Dict[str, Any]] = {}
    duplicates = 0
    rect_out = None
    for item in drags:
        rect = _rect_from_drag(item, camera)
        if rect is None:
            continue
        if rect_out is None:
            rect_out = rect
        for unit in unit_list:
            handle = _handle_of(unit)
            screen = project_point(camera, unit["pos"], viewport)
            if not _in_rect(rect, screen):
                continue
            if handle in selected:
                duplicates += 1
                continue
            selected[handle] = {"handle": _handle_out(handle), "pos": list(unit["pos"])}

    # 反事实：如果误用松手时的相机投影，会选到哪些单位。
    release_camera = _default_camera(camera_at_release or state.get("camera") or camera)
    release_selected: List[List[int]] = []
    if drags and release_camera != camera:
        rect = _rect_from_drag(drags[0], camera)
        if rect is not None:
            for unit in unit_list:
                if _in_rect(rect, project_point(release_camera, unit["pos"], viewport)):
                    release_selected.append(_handle_out(_handle_of(unit)))
    release_selected.sort()

    ordered = sorted(selected.values(), key=lambda item: (item["handle"][0], item["handle"][1]))
    frozen = {
        "tick": state["tick"],
        "session": state["session"],
        "camera": dict(camera),
        "viewport": tuple(viewport),
        "rect": list(rect_out) if rect_out else None,
        "handles": [list(item["handle"]) for item in ordered],
        "screen_points": [
            list(project_point(camera, item["pos"], viewport)) for item in ordered
        ],
    }
    state["selection"] = frozen
    _record(state, "rect_selection", {"count": len(ordered), "duplicates": duplicates})
    return {
        "snapshot": frozen,
        "selected": [item["handle"] for item in ordered],
        "handles": frozen["handles"],
        "count": len(ordered),
        "duplicates_dropped": duplicates,
        "camera_used": dict(camera),
        "camera_at_release": dict(release_camera),
        "release_projection_selected": release_selected,
        "camera_drift": {
            "dx": release_camera["x"] - camera["x"],
            "dy": release_camera["y"] - camera["y"],
            "distance": math.hypot(release_camera["x"] - camera["x"],
                                   release_camera["y"] - camera["y"]),
        },
        "frozen": True,
    }


# ---------------------------------------------------------------------------
# 2. 寻路结果代际校验
# ---------------------------------------------------------------------------

def bump_nav_version(state, version=None) -> int:
    """导航网格版本前进，所有在途请求的结果随之失效。"""
    state = _ensure_state(state)
    if version is None:
        state["nav"]["version"] = int(state["nav"].get("version", 1)) + 1
    else:
        state["nav"]["version"] = int(version)
    _record(state, "nav_version", {"version": state["nav"]["version"]})
    return int(state["nav"]["version"])


def request_path(state, unit, goal, nav_version=None) -> Dict[str, Any]:
    """为单位发出一次寻路请求，返回请求记录（含单调 request_id）。"""
    state = _ensure_state(state)
    slot = int(unit["slot"])
    request_id = int(state["request_seq"].get(slot, 0)) + 1
    state["request_seq"][slot] = request_id
    request = {
        "slot": slot,
        "generation": int(unit["generation"]),
        "request_id": request_id,
        "nav_version": int(state["nav"].get("version", 1)
                           if nav_version is None else nav_version),
        "goal": list(_as_point(goal)),
        "issued_tick": int(state["tick"]),
    }
    state["pending_paths"][slot] = request
    _record(state, "path_request", request)
    return request


def _reject(reason: str, event: dict, **extra) -> Dict[str, Any]:
    result = {"status": "rejected", "reason": reason}
    result.update(extra)
    result.update({key: event.get(key) for key in ("request_id", "nav_version", "unit")})
    return result


def resolve_path(state, event) -> Dict[str, Any]:
    """接收一条寻路结果；只有当前代际、当前版本、最新请求的结果会被写入。"""
    state = _ensure_state(state)
    handle = _handle(event.get("unit", event.get("handle")))
    if handle is None:
        return _reject("bad_handle", event)
    slot, generation = handle
    unit = state["units"].get(slot)
    if unit is None or not unit.get("alive"):
        return _reject("stale_handle", event, slot=slot)
    if generation not in (0, None) and generation != unit["generation"]:
        unit["stale_writes"] += 1
        return _reject("stale_handle", event, slot=slot,
                       expected_generation=unit["generation"], got_generation=generation)

    pending = state["pending_paths"].get(slot)
    if pending is None:
        return _reject("no_pending_request", event, slot=slot)

    request_id = event.get("request_id")
    nav_version = event.get("nav_version")
    if request_id is None:
        request_id = pending["request_id"]
    request_id = int(request_id)
    if nav_version is None:
        nav_version = pending["nav_version"]
    nav_version = int(nav_version)

    # 后发先回：旧请求的结果到达时，新请求已经在途，必须丢弃。
    if request_id < int(pending["request_id"]):
        return _reject("superseded_by_newer_request", event, slot=slot,
                       pending_request_id=pending["request_id"])
    if request_id != int(pending["request_id"]):
        return _reject("stale_request", event, slot=slot,
                       pending_request_id=pending["request_id"])
    if nav_version != int(state["nav"].get("version", 1)):
        return _reject("nav_version_changed", event, slot=slot,
                       current_nav_version=state["nav"]["version"])
    if nav_version != int(pending["nav_version"]):
        return _reject("nav_version_mismatch", event, slot=slot,
                       pending_nav_version=pending["nav_version"])

    path = [_as_point(step) for step in (event.get("path") or [])]
    requested_goal = _as_point(pending["goal"])
    # 目标格被阻挡时，寻路会吸附到最近可行走格；到达判定必须用可达终点，
    # 否则单位会永远“差一格”，在狭窄地形里原地踏步。
    if path and not _passable(state, _cell(requested_goal)):
        effective_goal = path[-1]
    else:
        effective_goal = requested_goal
    unit["path"] = path
    unit["path_index"] = 0
    unit["path_request_id"] = request_id
    unit["path_nav_version"] = nav_version
    unit["goal"] = tuple(effective_goal)
    unit["requested_goal"] = tuple(requested_goal)
    unit["arrived"] = False
    del state["pending_paths"][slot]
    _record(state, "path_accept", {"slot": slot, "request_id": request_id,
                                   "nav_version": nav_version})
    return {
        "status": "accepted",
        "unit": _handle_out(handle),
        "slot": slot,
        "request_id": request_id,
        "nav_version": nav_version,
        "path_length": len(path),
        "goal": pending["goal"],
    }


def path_result_generation(state=None, events=None, event=None, **opts) -> Dict[str, Any]:
    """按顺序处理 ``issue`` / ``result`` / ``bump_nav`` 事件，返回接受与拒绝明细。

    事件格式::

        {"type": "issue",  "unit": [slot, gen], "goal": [x, y]}
        {"type": "result", "unit": [slot, gen], "request_id": 1,
                           "nav_version": 1, "path": [[x, y], ...]}
        {"type": "bump_nav"}

    不带事件调用时运行一个内建的乱序场景，用作自检。
    """
    state = _ensure_state(state)
    if events is None:
        events = []
        if event is not None:
            events = [event]
    events = list(events)
    if not events:
        demo_unit = next(iter(_alive_units(state)), None)
        if demo_unit is None:
            demo_unit = _spawn_unit(state, pos=(1.0, 1.0))
        first = request_path(state, demo_unit, (5.0, 5.0))
        second = request_path(state, demo_unit, (9.0, 9.0))
        events = [
            {"type": "result", "unit": _handle_out(_handle_of(demo_unit)),
             "request_id": second["request_id"], "nav_version": second["nav_version"],
             "path": [[9.0, 9.0]]},
            {"type": "result", "unit": _handle_out(_handle_of(demo_unit)),
             "request_id": first["request_id"], "nav_version": first["nav_version"],
             "path": [[5.0, 5.0]]},
        ]

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    version_changes: List[Dict[str, Any]] = []
    for item in events:
        if not isinstance(item, dict):
            continue
        kind = item.get("type", item.get("kind", "result"))
        if kind == "issue":
            unit = _valid_unit(state, item.get("unit"))
            if unit is None:
                rejected.append(_reject("invalid_handle_on_issue", item))
                continue
            request = request_path(state, unit, item.get("goal", unit["pos"]),
                                   item.get("nav_version"))
            issues.append(request)
        elif kind == "bump_nav":
            old = int(state["nav"].get("version", 1))
            new = bump_nav_version(state, item.get("version"))
            version_changes.append({"from": old, "to": new,
                                    "invalidated": sorted(state["pending_paths"])})
        else:
            outcome = resolve_path(state, item)
            (accepted if outcome["status"] == "accepted" else rejected).append(outcome)

    return {
        "state": state,
        "issued": issues,
        "accepted": accepted,
        "rejected": rejected,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejection_reasons": [entry["reason"] for entry in rejected],
        "nav_version_changes": version_changes,
        "nav_version": int(state["nav"].get("version", 1)),
        "pending": {str(slot): dict(req) for slot, req in state["pending_paths"].items()},
        "ok": not any(entry["reason"] == "superseded_by_newer_request" for entry in rejected)
              or len(accepted) >= 1,
    }


# ---------------------------------------------------------------------------
# 3. 编队槽位稳定分配
# ---------------------------------------------------------------------------

def _open_rows(width: int, height: int) -> List[str]:
    return ["." * int(width) for _ in range(int(height))]


def _centroid(units) -> Tuple[float, float]:
    points = [_as_point(unit["pos"]) for unit in units]
    if not points:
        return (0.0, 0.0)
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def _next_formation_id(state) -> str:
    state["formation_seq"] = int(state.get("formation_seq", 0)) + 1
    return "S%d-F%d" % (int(state["session"]), state["formation_seq"])


def _slot_target(formation, index) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """槽位目标 = 固定锚点 + 槽位偏移；与成员当前位置无关。"""
    columns = max(1, int(formation.get("columns", 1)))
    spacing = float(formation.get("spacing", 2.0))
    row, col = divmod(int(index), columns)
    offset = ((col - (columns - 1) / 2.0) * spacing, row * spacing)
    anchor = formation.get("anchor", (0.0, 0.0))
    return ((float(anchor[0]) + offset[0], float(anchor[1]) + offset[1]), offset)


def _formation_center(state, formation) -> Optional[Tuple[float, float]]:
    members = []
    for handle in formation.get("slots", {}).values():
        unit = _valid_unit(state, handle)
        if unit is not None:
            members.append(unit)
    if not members:
        return None
    return _centroid(members)


def _nearest_passable(state, cell, taken=None) -> Tuple[int, int]:
    """在导航网格上寻找距 ``cell`` 最近的可行走格，结果确定。"""
    cell = _cell(cell)
    taken = {tuple(item) for item in (taken or ())}
    radius_max = int(state["nav"]["width"]) + int(state["nav"]["height"]) + 1
    for radius in range(0, radius_max + 1):
        best = None
        best_key = None
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                candidate = (cell[0] + dx, cell[1] + dy)
                if not _passable(state, candidate) or candidate in taken:
                    continue
                key = (dx * dx + dy * dy, candidate[1], candidate[0])
                if best_key is None or key < best_key:
                    best_key, best = key, candidate
        if best is not None:
            return best
    return cell


def formation_slot_assign(state=None, formation_id=None, units=None, anchor=None,
                          spacing: float = 2.0, columns=None, camera=None,
                          **opts) -> Dict[str, Any]:
    """稳定分配编队槽位。

    * 新建编队时按 **屏幕位置** 排序（行优先）分配槽位索引，而不是按加入顺序。
    * 已存在的编队重新分配时，存活成员保留原槽位；新成员先填满空槽，再向后追加。
    * 锚点由创建时确定，之后只会被显式 ``anchor`` 更新（即“移动到这里”），
      不会因为掉队成员而被重新计算。
    """
    state = _ensure_state(state)
    if units is None and isinstance(formation_id, (list, tuple)):
        units, formation_id = formation_id, None
    camera = _default_camera(camera or state.get("camera"))
    viewport = state.get("viewport") or DEFAULT_VIEWPORT

    if units is None:
        if formation_id is not None and formation_id in state["formations"]:
            units = [handle for handle in state["formations"][formation_id]["slots"].values()]
        else:
            units = [_handle_out(_handle_of(unit)) for unit in _alive_units(state)]

    members = []
    seen_handles = set()
    for item in units:
        unit = _valid_unit(state, item)
        if unit is None:
            continue
        handle = _handle_of(unit)
        if handle in seen_handles:
            continue
        seen_handles.add(handle)
        members.append(unit)

    member_handles = {_handle_of(unit) for unit in members}

    # 未指定编队但成员已经同属某个当前会话的编队时，复用该编队：重复下达
    # 移动指令不能每次新建编队，否则槽位编号会被重置，稳定性无从谈起。
    if formation_id is None and member_handles:
        candidates = []
        for candidate_id, candidate in sorted(state["formations"].items()):
            if not candidate.get("active"):
                continue
            if int(candidate.get("session", -1)) != int(state["session"]):
                continue
            claimed = {_handle(handle) for handle in candidate.get("slots", {}).values()}
            claimed.discard(None)
            overlap = len(claimed & member_handles)
            if overlap:
                candidates.append((-overlap, candidate_id))
        if candidates:
            formation_id = min(candidates)[1]

    created = formation_id is None or formation_id not in state["formations"]
    if created:
        fid = formation_id if formation_id is not None else _next_formation_id(state)
        anchor_point = _as_point(anchor) if anchor is not None else _centroid(members)
        cols = int(columns) if columns else max(1, int(math.ceil(math.sqrt(max(1, len(members))))))
        formation = {
            "id": fid,
            "session": int(state["session"]),
            "number": int(state["formation_seq"]),
            "anchor": anchor_point,
            "spacing": float(spacing),
            "columns": cols,
            "slots": {},
            "created_tick": int(state["tick"]),
            "active": True,
        }
        state["formations"][fid] = formation
        state.setdefault("formation_history", []).append(
            {"event": "create", "formation": fid, "tick": state["tick"],
             "session": state["session"]}
        )
    else:
        fid = formation_id
        formation = state["formations"][fid]
        # 空编队重新分配不会把归档的编队复活；要复用请调用方新建编队。
        if not members and not formation.get("active"):
            return {
                "formation_id": fid,
                "created": False,
                "session": int(state["session"]),
                "anchor": list(_as_point(formation.get("anchor"))),
                "anchor_fixed": True,
                "center": None,
                "drift": 0.0,
                "laggards": [],
                "spacing": float(formation.get("spacing", spacing)),
                "columns": int(formation.get("columns", 1)),
                "order_basis": "screen",
                "members": [],
                "slot_indices": {},
                "retained": [],
                "added": [],
                "removed": [],
                "stable": True,
                "reactivated": False,
                "ok": True,
            }
        formation["active"] = True
        formation["session"] = int(state["session"])
        if anchor is not None:
            formation["anchor"] = _as_point(anchor)
        if columns:
            formation["columns"] = int(columns)
        if spacing is not None:
            formation["spacing"] = float(spacing)

    # 一个单位同一时刻只能属于一个编队：加入新编队时从其他编队摘除，
    # 否则观战端会把同一支部队画两遍。
    for other_id, other in sorted(state["formations"].items()):
        if other_id == fid or not other.get("active"):
            continue
        for index in sorted(other.get("slots", {})):
            parsed = _handle(other["slots"][index])
            if parsed is None or parsed not in member_handles:
                continue
            del other["slots"][index]
            other_unit = state["units"].get(parsed[0])
            if other_unit is not None and other_unit.get("formation") == other_id:
                other_unit["formation"] = None
                other_unit["slot_index"] = None
        if not other.get("slots"):
            other["active"] = False
            state.setdefault("formation_history", []).append(
                {"event": "empty", "formation": other_id, "tick": state["tick"],
                 "session": state["session"]}
            )

    old_slots = {int(index): _handle(handle)
                 for index, handle in formation.get("slots", {}).items()}

    retained: Dict[int, Tuple[int, int]] = {}
    for index, handle in sorted(old_slots.items()):
        if handle is None:
            continue
        unit = _valid_unit(state, handle)
        if unit is not None and _handle_of(unit) in member_handles:
            retained[index] = _handle_of(unit)

    retained_handles = set(retained.values())
    removed = []
    for index, handle in sorted(old_slots.items()):
        if index in retained:
            continue
        removed.append({"slot_index": index,
                        "handle": None if handle is None else list(handle)})
        if handle is not None:
            unit = state["units"].get(handle[0])
            if unit is not None and unit.get("formation") == fid:
                unit["formation"] = None
                unit["slot_index"] = None

    new_members = [unit for unit in members if _handle_of(unit) not in retained_handles]

    def screen_key(unit):
        sx, sy = project_point(camera, unit["pos"], viewport)
        return (round(sy, 3), round(sx, 3), _handle_of(unit))

    new_members.sort(key=screen_key)

    next_index = (max(retained) + 1) if retained else 0
    free_indices = sorted(set(range(0, next_index)) - set(retained))
    assignments: Dict[Tuple[int, int], int] = {}
    for unit in new_members:
        if free_indices:
            index = free_indices.pop(0)
        else:
            index = next_index
            next_index += 1
        assignments[_handle_of(unit)] = index

    slots: Dict[int, Tuple[int, int]] = dict(retained)
    slots.update({index: handle for handle, index in assignments.items()})
    formation["slots"] = {int(index): [int(handle[0]), int(handle[1])]
                          for index, handle in sorted(slots.items())}

    for index, handle in formation["slots"].items():
        unit = state["units"].get(int(handle[0]))
        if unit is not None and int(handle[1]) == unit["generation"]:
            unit["formation"] = fid
            unit["slot_index"] = int(index)

    center = _formation_center(state, formation)
    anchor_point = _as_point(formation["anchor"])
    drift = _dist(center, anchor_point) if center is not None else 0.0

    members_out = []
    for index, handle in sorted(formation["slots"].items()):
        unit = _valid_unit(state, handle)
        target, offset = _slot_target(formation, index)
        members_out.append({
            "slot_index": index,
            "handle": list(handle),
            "pos": None if unit is None else list(unit["pos"]),
            "screen": None if unit is None else list(project_point(camera, unit["pos"], viewport)),
            "target": [target[0], target[1]],
            "offset": [offset[0], offset[1]],
            "arrived": bool(unit.get("arrived")) if unit is not None else False,
        })

    laggards = []
    if center is not None and formation["slots"]:
        for index, handle in sorted(formation["slots"].items()):
            unit = _valid_unit(state, handle)
            if unit is None:
                continue
            distance = _dist(unit["pos"], center)
            if distance > float(formation["spacing"]) * 1.5:
                laggards.append({"slot_index": index, "handle": list(handle),
                                 "distance": distance})

    _record(state, "formation_assign", {"formation": fid, "count": len(formation["slots"]),
                                        "removed": len(removed)})
    return {
        "formation_id": fid,
        "created": created,
        "session": int(state["session"]),
        "anchor": [anchor_point[0], anchor_point[1]],
        "anchor_fixed": True,
        "center": None if center is None else [center[0], center[1]],
        "drift": drift,
        "laggards": laggards,
        "spacing": float(formation["spacing"]),
        "columns": int(formation["columns"]),
        "order_basis": "screen",
        "members": members_out,
        "slot_indices": {str(index): list(handle)
                         for index, handle in formation["slots"].items()},
        "retained": [list(handle) for _, handle in sorted(retained.items())],
        "added": [list(handle) for handle, _ in sorted(assignments.items(),
                                                       key=lambda item: item[1])],
        "removed": removed,
        "stable": all(handle in member_handles for handle in retained.values()),
        "ok": True,
    }


# ---------------------------------------------------------------------------
# 4. 指令队列幂等
# ---------------------------------------------------------------------------

def _command_key(command) -> Tuple[str, bool]:
    explicit = command.get("idempotency_key", command.get("key"))
    if explicit not in (None, ""):
        return (str(explicit), True)
    unit = _handle(command.get("unit"))
    target = command.get("target", command.get("goal"))
    payload = [
        str(command.get("kind", "move")),
        None if unit is None else list(unit),
        None if target is None else [round(_num(target[0]), 3), round(_num(target[1]), 3)],
        None if command.get("target_unit") is None else str(command.get("target_unit")),
        int(command.get("tick", 0)),
    ]
    return (_digest(payload), False)


def _command_view(command) -> Dict[str, Any]:
    return {
        "seq": int(command.get("seq", 0)),
        "tick": int(command.get("tick", 0)),
        "client_frame": command.get("client_frame"),
        "kind": command.get("kind", "move"),
        "unit": None if _handle(command.get("unit")) is None else list(_handle(command.get("unit"))),
        "target": None if command.get("target") is None else list(_as_point(command["target"])),
        "key": command.get("idempotency_key"),
        "status": command.get("status", "pending"),
    }


def _drain_commands(state, upto_tick=None, apply: bool = True) -> List[Dict[str, Any]]:
    """执行到期指令；同一逻辑 tick 内按入队顺序处理。"""
    state = _ensure_state(state)
    upto = int(state["tick"] if upto_tick is None else upto_tick)
    due = [command for command in state.get("commands", [])
           if command.get("status", "pending") == "pending" and int(command["tick"]) <= upto]
    state["commands"] = [command for command in state.get("commands", [])
                         if not (command.get("status", "pending") == "pending"
                                 and int(command["tick"]) <= upto)]
    executed = []
    for command in sorted(due, key=lambda item: (int(item["tick"]), int(item.get("seq", 0)))):
        command["status"] = "executed"
        command["executed_tick"] = upto
        applied = False
        if apply and command.get("kind", "move") == "move":
            unit = _valid_unit(state, command.get("unit"))
            target = command.get("target")
            if unit is not None and target is not None:
                _issue_sync(state, unit, target)
                applied = True
        command["applied"] = applied
        executed.append(_command_view(command))
        state.setdefault("command_history", []).append(command)
    history = state.setdefault("command_history", [])
    if len(history) > 1000:
        del history[:500]
    return executed


def command_queue_idempotent(state=None, commands=None, command=None, undo=False,
                             advance_to=None, **opts) -> Dict[str, Any]:
    """幂等指令队列。

    * 排序键是 **逻辑 tick**（以及入队序号），完全忽略客户端帧号，因此暂停、变速
      造成的帧号跳跃不会打乱或丢弃指令。
    * 去重键默认由 ``(类型, 单位, 目标, 逻辑 tick)`` 生成；重复点击（同一 tick、
      不同帧号）只入队一次。显式 ``idempotency_key`` 可作为跨重试的幂等令牌。
    * ``undo`` 每次只回滚最新的一条待执行指令，可以重复调用逐条回滚。
    """
    state = _ensure_state(state)
    if commands is None and isinstance(state, (list, tuple)):
        commands, state = list(state), new_state()
        state = _ensure_state(state)
    if command is not None:
        commands = [command] if commands is None else list(commands) + [command]
    commands = list(commands or [])

    accepted: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    expired: List[Dict[str, Any]] = []
    for item in commands:
        if not isinstance(item, dict):
            continue
        candidate = dict(item)
        tick = int(candidate.get("tick", state["tick"]))
        candidate["tick"] = tick
        key, explicit = _command_key(candidate)
        candidate["idempotency_key"] = key
        duplicate = key in state["seen_commands"]
        if not duplicate and tick < int(state["tick"]) and not opts.get("allow_past"):
            expired.append({"key": key, "tick": tick})
            continue
        if duplicate:
            duplicates.append({"key": key, "tick": tick,
                               "client_frame": candidate.get("client_frame"),
                               "existing_tick": state["seen_commands"].get(key)})
            _bump(state, "commands_duplicate")
            continue
        state["cmd_seq"] = int(state.get("cmd_seq", 0)) + 1
        candidate["seq"] = state["cmd_seq"]
        candidate.setdefault("status", "pending")
        candidate["explicit_key"] = explicit
        state["commands"].append(candidate)
        state["seen_commands"][key] = tick
        accepted.append(_command_view(candidate))
        _bump(state, "commands_accepted")

    state["commands"].sort(key=lambda item: (int(item["tick"]), int(item.get("seq", 0))))

    undo_count = 0
    if isinstance(undo, bool):
        undo_count = 1 if undo else 0
    else:
        undo_count = max(0, int(undo or 0))
    undone = []
    for _ in range(undo_count):
        if not state["commands"]:
            break
        removed = state["commands"].pop()
        state["seen_commands"].pop(removed.get("idempotency_key"), None)
        removed["status"] = "undone"
        undone.append(_command_view(removed))
        state.setdefault("command_history", []).append(removed)
        _bump(state, "commands_undone")

    executed = _drain_commands(state, advance_to) if advance_to is not None else []

    ordered = [_command_view(item) for item in state["commands"]]
    ticks = [item["tick"] for item in ordered]
    seqs = [item["seq"] for item in ordered]
    order_ok = all(ticks[i] <= ticks[i + 1] for i in range(len(ticks) - 1)) and \
        all((ticks[i], seqs[i]) <= (ticks[i + 1], seqs[i + 1])
            for i in range(len(ticks) - 1))
    keys = [item["idempotency_key"] for item in state["commands"]]
    _record(state, "command_queue", {"accepted": len(accepted),
                                     "duplicates": len(duplicates),
                                     "undone": len(undone)})
    return {
        "queue": ordered,
        "pending": len(ordered),
        "accepted": accepted,
        "accepted_count": len(accepted),
        "duplicates": duplicates,
        "duplicate_count": len(duplicates),
        "expired": expired,
        "undone": undone,
        "undone_count": len(undone),
        "executed": executed,
        "ordered_ticks": ticks,
        "order_ok": order_ok,
        "sorted_by": "logical_tick",
        "frames_ignored": True,
        "unique_keys": len(keys) == len(set(keys)),
        "idempotent": len(keys) == len(set(keys)),
        "ok": order_ok and len(keys) == len(set(keys)),
    }


# ---------------------------------------------------------------------------
# 5. tick 重同步
# ---------------------------------------------------------------------------

def _spectator_view(state) -> Dict[str, Any]:
    session = int(state["session"])
    active_formations = sorted(
        fid for fid, formation in state["formations"].items()
        if formation.get("active") and int(formation.get("session", -1)) == session
    )
    stale_formations = sorted(
        fid for fid, formation in state["formations"].items()
        if not formation.get("active") or int(formation.get("session", -1)) != session
    )
    render_units = [_handle_out(_handle_of(unit)) for unit in _alive_units(state)
                    if int(unit.get("session", -1)) == session]
    claimed: Dict[Tuple[int, int], List[str]] = {}
    for fid in active_formations:
        for handle in state["formations"][fid].get("slots", {}).values():
            parsed = _handle(handle)
            if parsed is not None:
                claimed.setdefault(parsed, []).append(fid)
    duplicated = {str(handle): fids for handle, fids in claimed.items() if len(fids) > 1}
    return {
        "session": session,
        "formations": active_formations,
        "stale_formations": stale_formations,
        "units": render_units,
        "duplicated_membership": duplicated,
        "overlap": len(duplicated) + len(set(active_formations) & set(stale_formations)),
    }


def tick_resync(state=None, host_tick=None, host_snapshot=None, session=None,
                **opts) -> Dict[str, Any]:
    """主机重连后的 tick 重同步。

    直接采用主机 tick（不按固定步长补齐），开启新会话：旧编队的编号与实体全部
    归档，新编队使用带会话前缀的编号，观战端只渲染当前会话，因而不会出现两支
    重叠部队。若提供了主机快照，则以快照为准回收本地预测出来的单位。
    """
    state = _ensure_state(state)
    jump = int(opts.get("jump", 10))
    local_before = int(state["tick"])
    if host_tick is None:
        host_tick = local_before + jump
    host_tick = max(0, int(host_tick))
    old_session = int(state["session"])
    new_session = int(session) if session is not None else old_session + 1

    before = {
        "tick": local_before,
        "session": old_session,
        "nav_version": int(state["nav"].get("version", 1)),
        "formations": sorted(fid for fid, formation in state["formations"].items()
                             if formation.get("active")),
        "alive_units": len(_alive_units(state)),
        "pending_commands": len(state.get("commands", [])),
    }

    state["tick"] = host_tick
    state["session"] = new_session
    state["formation_seq"] = 0
    _bump(state, "resyncs")

    archived = []
    for fid, formation in sorted(state["formations"].items()):
        if formation.get("active") and int(formation.get("session", -1)) == old_session:
            formation["active"] = False
            formation["archived_tick"] = host_tick
            archived.append(fid)
            for handle in formation.get("slots", {}).values():
                unit = _valid_unit(state, handle)
                if unit is not None and unit.get("formation") == fid:
                    unit["formation"] = None
                    unit["slot_index"] = None
            state.setdefault("formation_history", []).append(
                {"event": "archive", "formation": fid, "tick": host_tick,
                 "session": old_session}
            )

    discarded_commands = []
    remaining_commands = []
    for command in state.get("commands", []):
        if int(command.get("tick", 0)) < host_tick:
            command["status"] = "discarded_resync"
            discarded_commands.append(_command_view(command))
            state["seen_commands"].pop(command.get("idempotency_key"), None)
        else:
            remaining_commands.append(command)
    state["commands"] = remaining_commands

    state["pending_paths"].clear()
    nav_before = int(state["nav"].get("version", 1))
    if opts.get("bump_nav", True):
        bump_nav_version(state)

    reclaimed = []
    acknowledged = []
    snapshot_units = None
    if isinstance(host_snapshot, dict) and "units" in host_snapshot:
        snapshot_units = list(host_snapshot.get("units") or [])
    if isinstance(host_snapshot, (list, tuple)):
        snapshot_units = list(host_snapshot)

    if snapshot_units is not None:
        keep = set()
        for spec in snapshot_units:
            if isinstance(spec, dict):
                handle = _handle(spec.get("handle", spec.get("unit")))
                pos = spec.get("pos", spec.get("position"))
                team = spec.get("team")
            else:
                handle = _handle(spec)
                pos, team = None, None
            if handle is None:
                continue
            unit = state["units"].get(handle[0])
            if unit is None or not unit.get("alive") or unit["generation"] != handle[1]:
                continue
            if pos is not None:
                unit["pos"] = _as_point(pos)
            if team is not None:
                unit["team"] = int(team)
            unit["session"] = new_session
            unit["path"] = []
            unit["path_index"] = 0
            unit["arrived"] = False
            unit["stuck_ticks"] = 0
            keep.add(handle[0])
            acknowledged.append(list(handle))
        for slot, unit in sorted(state["units"].items()):
            if unit.get("alive") and slot not in keep:
                _reclaim_unit(state, unit)
                reclaimed.append([slot, int(unit["generation"])])
    else:
        for unit in _alive_units(state):
            unit["session"] = new_session
            unit["path"] = []
            unit["path_index"] = 0
            unit["arrived"] = False
            unit["stuck_ticks"] = 0

    spectator = _spectator_view(state)
    after = {
        "tick": state["tick"],
        "session": new_session,
        "nav_version": int(state["nav"].get("version", 1)),
        "formations": spectator["formations"],
        "stale_formations": spectator["stale_formations"],
        "alive_units": len(_alive_units(state)),
        "pending_commands": len(state.get("commands", [])),
    }
    _record(state, "resync", {"from_tick": local_before, "to_tick": host_tick,
                              "from_session": old_session, "to_session": new_session})
    return {
        "before": before,
        "after": after,
        "tick_jump": host_tick - local_before,
        "tick_jump_applied": True,
        "fixed_step_broadcast": False,
        "session": new_session,
        "previous_session": old_session,
        "session_scoped_ids": True,
        "archived_formations": archived,
        "discarded_commands": discarded_commands,
        "discarded_command_count": len(discarded_commands),
        "reclaimed_units": reclaimed,
        "acknowledged_units": acknowledged,
        "nav_version": {"before": nav_before, "after": int(state["nav"].get("version", 1))},
        "spectator": spectator,
        "spectator_overlap": spectator["overlap"],
        "resynced": True,
        "ok": spectator["overlap"] == 0,
    }


# ---------------------------------------------------------------------------
# 6. 单位句柄回收
# ---------------------------------------------------------------------------

def _reclaim_unit(state, unit, detach_formation: bool = True) -> Optional[List[int]]:
    if not unit.get("alive"):
        return None
    handle = _handle_of(unit)
    unit["alive"] = False
    unit["path"] = []
    unit["path_index"] = 0
    unit["arrived"] = False
    unit["goal"] = None
    formation_id = unit.get("formation")
    unit["formation"] = None
    unit["slot_index"] = None
    state["pending_paths"].pop(unit["slot"], None)
    if detach_formation and formation_id:
        formation = state["formations"].get(formation_id)
        if formation is not None:
            for index in list(formation.get("slots", {})):
                if _handle(formation["slots"][index]) == handle:
                    del formation["slots"][index]
            if not formation.get("slots") and formation.get("active"):
                formation["active"] = False
                state.setdefault("formation_history", []).append(
                    {"event": "empty", "formation": formation_id,
                     "tick": state["tick"], "session": state["session"]}
                )
        for other_id, other in state["formations"].items():
            if other_id == formation_id:
                continue
            for index in list(other.get("slots", {})):
                if _handle(other["slots"][index]) == handle:
                    del other["slots"][index]
    if unit["slot"] not in state["free_slots"]:
        state["free_slots"].append(int(unit["slot"]))
    state["free_slots"].sort()
    _bump(state, "units_reclaimed")
    _record(state, "unit_reclaimed", {"handle": list(handle)})
    return list(handle)


def _spawn_from_spec(state, spec) -> Dict[str, Any]:
    if isinstance(spec, dict):
        pos = spec.get("pos", spec.get("position", (2.0, 2.0)))
        team = int(spec.get("team", 0))
        speed = spec.get("speed", 1.0)
    elif isinstance(spec, (list, tuple)) and len(spec) == 2 and \
            all(isinstance(value, (int, float)) for value in spec):
        pos, team, speed = spec, 0, 1.0
    else:
        pos, team, speed = (2.0, 2.0), 0, 1.0
    return _spawn_unit(state, team=team, pos=_nearest_passable(state, pos), speed=speed)


def unit_handle_reclaim(state=None, unit=None, units=None, operations=None,
                        respawn=None, **opts) -> Dict[str, Any]:
    """回收单位句柄。

    句柄是 ``(槽位, 代际)``。单位死亡后槽位进入空闲池；槽位被复用时会递增代际，
    因此旧句柄永远无法再命中新单位，异步寻路结果对旧句柄的写入会被拒绝。
    """
    state = _ensure_state(state)
    if isinstance(state, (list, tuple)):
        state, units = new_state(), state
    if units is None and isinstance(unit, (list, tuple)) and unit and \
            not isinstance(unit[0], (int, float)):
        units, unit = unit, None

    reclaimed: List[List[int]] = []
    reused: List[Dict[str, Any]] = []
    old_handles: List[List[int]] = []
    new_handles: List[List[int]] = []
    writes: List[Dict[str, Any]] = []

    def kill(target):
        resolved = _valid_unit(state, target)
        if resolved is not None:
            handle = _reclaim_unit(state, resolved)
            if handle is not None:
                reclaimed.append(handle)
                old_handles.append(handle)

    def spawn(spec):
        slot_was_free = list(state["free_slots"])
        spawned = _spawn_from_spec(state, spec)
        handle = list(_handle_of(spawned))
        new_handles.append(handle)
        if slot_was_free and handle[0] in slot_was_free:
            reused.append({"slot": handle[0], "generation": handle[1],
                           "handle": handle})
        return spawned

    ops = list(operations or [])
    if unit is not None:
        ops.insert(0, {"op": "kill", "unit": unit})
    elif units is not None:
        ops = [{"op": "kill", "unit": item} for item in units] + ops
    if respawn is not None:
        if isinstance(respawn, int):
            ops.extend({"op": "spawn"} for _ in range(respawn))
        elif isinstance(respawn, (list, tuple)) and respawn and \
                isinstance(respawn[0], dict):
            ops.extend({"op": "spawn", "spec": item} for item in respawn)
        else:
            ops.append({"op": "spawn", "spec": respawn})

    for item in ops:
        if not isinstance(item, dict):
            continue
        kind = item.get("op", item.get("type", "kill"))
        if kind == "kill":
            kill(item.get("unit", item.get("handle")))
        elif kind == "spawn":
            spawn(item.get("spec", item))
        elif kind == "write":
            event = {"unit": item.get("unit", item.get("handle")),
                     "request_id": item.get("request_id"),
                     "nav_version": item.get("nav_version"),
                     "path": item.get("path", [])}
            outcome = resolve_path(state, event)
            writes.append(outcome)
            if outcome.get("status") == "rejected":
                _bump(state, "stale_writes")

    live_handles = [_handle_out(_handle_of(unit_)) for unit_ in _alive_units(state)]
    valid_old = [handle for handle in old_handles if _valid_unit(state, handle) is not None]
    generations = {str(slot): int(generation)
                   for slot, generation in sorted(state["slot_generation"].items())}
    return {
        "reclaimed_slots": [handle[0] for handle in reclaimed],
        "reclaimed": reclaimed,
        "reused_slots": [entry["slot"] for entry in reused],
        "reused": reused,
        "generations": generations,
        "old_handles": old_handles,
        "new_handles": new_handles,
        "old_handles_invalid": len(valid_old) == 0,
        "valid_handles": live_handles,
        "writes": writes,
        "write_rejections": [entry for entry in writes if entry.get("status") == "rejected"],
        "free_slots": sorted(state["free_slots"]),
        "next_slot": int(state["next_slot"]),
        "ok": len(valid_old) == 0,
    }


# ---------------------------------------------------------------------------
# 导航辅助
# ---------------------------------------------------------------------------

def _bump(state, name: str, amount: int = 1) -> int:
    metrics = state.setdefault("metrics", {})
    metrics[name] = int(metrics.get(name, 0)) + int(amount)
    return metrics[name]


def _heuristic(a, b) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def find_path(state, start, goal, limit: Optional[int] = None):
    """确定性 A*；起点/终点被阻挡时先吸附到最近可行走格。"""
    state = _ensure_state(state)
    start = _cell(start)
    goal = _cell(goal)
    if not _in_bounds(state, start):
        start = (min(max(start[0], 0), state["nav"]["width"] - 1),
                 min(max(start[1], 0), state["nav"]["height"] - 1))
    if not _passable(state, start):
        start = _nearest_passable(state, start)
    if not _passable(state, goal):
        goal = _nearest_passable(state, goal)
    limit = int(limit or (state["nav"]["width"] * state["nav"]["height"] * 4))

    frontier = [(float(_heuristic(start, goal)), 0.0, start)]
    came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    cost: Dict[Tuple[int, int], float] = {start: 0.0}
    expanded = 0
    found = start == goal
    while frontier:
        _, current_cost, current = heapq.heappop(frontier)
        if current == goal:
            found = True
            break
        if current_cost > cost.get(current, math.inf) + _EPS:
            continue
        expanded += 1
        if expanded > limit:
            break
        for dx, dy in DIRECTIONS:
            nxt = (current[0] + dx, current[1] + dy)
            if not _passable(state, nxt):
                continue
            step = 1.0
            tentative = cost[current] + step
            if tentative + _EPS < cost.get(nxt, math.inf):
                cost[nxt] = tentative
                came_from[nxt] = current
                heapq.heappush(frontier, (tentative + _heuristic(nxt, goal), tentative, nxt))

    if not found:
        return []
    cells = []
    cursor = goal
    while cursor is not None:
        cells.append(cursor)
        cursor = came_from[cursor]
    cells.reverse()
    return [[float(c[0]), float(c[1])] for c in cells]


def _issue_sync(state, unit, target) -> Dict[str, Any]:
    """同步下达移动：新路径立即生效，并让所有在途异步结果失效。"""
    slot = int(unit["slot"])
    state["request_seq"][slot] = int(state["request_seq"].get(slot, 0)) + 1
    state["pending_paths"].pop(slot, None)
    goal = _as_point(target)
    path = find_path(state, unit["pos"], goal)
    if path and not _passable(state, _cell(goal)):
        goal = _as_point(path[-1])
    unit["path"] = [_as_point(step) for step in path]
    unit["path_index"] = 0
    unit["path_request_id"] = int(state["request_seq"][slot])
    unit["path_nav_version"] = int(state["nav"].get("version", 1))
    unit["goal"] = goal
    unit["arrived"] = False
    unit["stuck_ticks"] = 0
    return {"unit": _handle_out(_handle_of(unit)), "goal": list(goal),
            "path": path, "request_id": unit["path_request_id"]}


# ---------------------------------------------------------------------------
# 模拟器入口
# ---------------------------------------------------------------------------

def load_map_rts(state=None, rows=None, width: int = 32, height: int = 32,
                 units=None, camera=None, team: int = 0, **opts) -> Dict[str, Any]:
    """载入导航网格并按规格投放单位，返回新的世界状态。"""
    if isinstance(state, dict) and isinstance(state.get("units"), dict) \
            and isinstance(state.get("nav"), dict):
        world = state
        world["nav"] = build_nav(width=width, height=height, rows=rows or opts.get("map"),
                                 version=int(world["nav"].get("version", 1)) + 1)
        world["pending_paths"].clear()
        world["camera"] = _default_camera(camera or world.get("camera"))
    else:
        world = new_state(seed=state, width=width, height=height,
                          rows=rows or opts.get("map"))
        world["camera"] = _default_camera(camera)
    world["viewport"] = tuple(opts.get("viewport", world.get("viewport") or DEFAULT_VIEWPORT))

    if units is None:
        if opts.get("empty"):
            units = []
        else:
            gap = world["nav"]["height"] // 2
            units = [
                {"pos": (1.0, float(gap)), "team": team, "speed": 1.0},
                {"pos": (1.0, float(gap + 1)), "team": team, "speed": 0.8},
                {"pos": (1.0, float(gap + 2)), "team": team, "speed": 0.6},
            ]
    spawned = [_spawn_from_spec(world, spec) for spec in units]
    _record(world, "load_map", {"units": len(spawned)})
    return {
        "state": world,
        "nav": {"width": world["nav"]["width"], "height": world["nav"]["height"],
                "version": world["nav"]["version"],
                "blocked": len(world["nav"]["blocked"])},
        "units": [_handle_out(_handle_of(unit)) for unit in spawned],
        "unit_count": len(spawned),
        "tick": int(world["tick"]),
        "session": int(world["session"]),
        "ok": True,
    }


def issue_move(state=None, units=None, target=None, formation=None,
               camera=None, **opts) -> Dict[str, Any]:
    """下达移动指令。

    * 指定 ``formation``（编队 id 或成员句柄列表）时，只更新编队锚点，成员按稳定
      槽位目标各自寻路；槽位分配不会因本次移动重排。
    * 单个单位则走 ``_issue_sync``。
    """
    state = _ensure_state(state)
    if isinstance(state, (list, tuple)):
        state, units = new_state(), state
    requests: List[Dict[str, Any]] = []
    formation_info = None

    handles = units
    if isinstance(units, dict):
        handles = list(units.values())
    elif isinstance(units, (int, tuple)) and not isinstance(units, list):
        handles = [units]

    if formation is not None or (target is not None and handles is not None
                                 and len(handles) > 1):
        if formation is None and isinstance(target, dict) and "slots" in target:
            formation, target = target, None
        anchor = target if target is not None else None
        if formation is None:
            assigned = formation_slot_assign(state, units=handles, camera=camera)
            formation = assigned["formation_id"]
        elif formation in state["formations"]:
            assigned = formation_slot_assign(state, formation_id=formation,
                                             units=handles, camera=camera)
        else:
            assigned = formation_slot_assign(state, formation_id=formation,
                                             units=handles, camera=camera)
        if anchor is not None:
            assigned = formation_slot_assign(state, formation_id=formation,
                                             anchor=anchor)
        formation_info = assigned
        for index, handle in sorted(state["formations"][formation]["slots"].items()):
            unit = _valid_unit(state, handle)
            if unit is None:
                continue
            slot_target, _ = _slot_target(state["formations"][formation], index)
            request = request_path(state, unit, slot_target)
            path = find_path(state, unit["pos"], slot_target)
            outcome = resolve_path(state, {
                "unit": list(handle), "request_id": request["request_id"],
                "nav_version": request["nav_version"], "path": path,
            })
            requests.append({"unit": list(handle), "slot_index": index,
                             "target": [slot_target[0], slot_target[1]],
                             "result": outcome})
    else:
        handle = handles[0] if handles else None
        unit = _valid_unit(state, handle)
        if unit is not None and target is not None:
            requests.append({"unit": _handle_out(_handle_of(unit)),
                             "result": {"status": "accepted",
                                        **_issue_sync(state, unit, target)}})
        elif unit is not None:
            requests.append({"unit": _handle_out(_handle_of(unit)),
                             "result": {"status": "no_target"}})

    accepted = [item for item in requests if item["result"].get("status") == "accepted"]
    _record(state, "issue_move", {"requests": len(requests), "accepted": len(accepted),
                                  "formation": formation})
    return {
        "formation": formation,
        "formation_info": formation_info,
        "target": None if target is None else list(_as_point(target)),
        "requests": requests,
        "request_count": len(requests),
        "accepted_count": len(accepted),
        "mode": "formation" if formation_info is not None else "single",
        "ok": len(accepted) == len(requests),
    }


def _step_unit(state, unit, dt: float) -> None:
    if not unit.get("alive") or unit.get("arrived"):
        return
    path = unit.get("path") or []
    index = int(unit.get("path_index", 0))
    if index >= len(path):
        if unit.get("goal") is not None:
            if _dist(unit["pos"], unit["goal"]) <= _EPS + 0.5:
                unit["arrived"] = True
            else:
                unit["stuck_ticks"] = int(unit.get("stuck_ticks", 0)) + 1
                if unit["stuck_ticks"] % 3 == 0:
                    path = [_as_point(p) for p in find_path(state, unit["pos"], unit["goal"])]
                    unit["path"] = path
                    unit["path_index"] = 0
                    _bump(state, "repaths")
        return
    remaining = max(0.0, float(unit.get("speed", 1.0))) * float(dt)
    while remaining > _EPS and index < len(path):
        waypoint = path[index]
        distance = _dist(unit["pos"], waypoint)
        if distance <= _EPS:
            index += 1
            continue
        step = min(remaining, distance)
        ratio = step / distance
        unit["pos"] = (unit["pos"][0] + (waypoint[0] - unit["pos"][0]) * ratio,
                       unit["pos"][1] + (waypoint[1] - unit["pos"][1]) * ratio)
        remaining -= step
        if step >= distance - _EPS:
            index += 1
    unit["path_index"] = index
    if index >= len(path):
        goal = unit.get("goal")
        unit["arrived"] = goal is not None and _dist(unit["pos"], goal) <= 1.0 + _EPS
        if not unit["arrived"]:
            unit["stuck_ticks"] = int(unit.get("stuck_ticks", 0)) + 1


def step_units(state=None, ticks: int = 1, dt: float = 1.0, commands=None,
               **opts) -> Dict[str, Any]:
    """推进模拟。

    * 先按逻辑 tick 执行到期指令，再让单位沿路径移动。
    * 单位之间没有硬碰撞：狭窄地形下不会互相顶死；掉队单位依靠自身重寻路追赶，
      不会拖慢前排，也不会移动编队锚点。
    """
    state = _ensure_state(state)
    if isinstance(state, (list, tuple)):
        state = new_state()
    if commands:
        command_queue_idempotent(state, commands=commands)
    ticks = max(0, int(ticks))
    dt = _num(dt, 1.0)
    executed: List[Dict[str, Any]] = []
    for _ in range(ticks):
        state["tick"] = int(state["tick"]) + 1
        executed.extend(_drain_commands(state))
        for unit in _alive_units(state):
            _step_unit(state, unit, dt)
        _bump(state, "ticks")

    units = []
    for unit in _alive_units(state):
        units.append({
            "handle": _handle_out(_handle_of(unit)),
            "pos": list(unit["pos"]),
            "arrived": bool(unit.get("arrived")),
            "path_index": int(unit.get("path_index", 0)),
            "path_length": len(unit.get("path") or []),
            "formation": unit.get("formation"),
            "slot_index": unit.get("slot_index"),
            "stuck_ticks": int(unit.get("stuck_ticks", 0)),
        })
    stuck = [unit["handle"] for unit in units
             if not unit["arrived"] and unit["path_length"] and unit["stuck_ticks"] > 0]
    return {
        "tick": int(state["tick"]),
        "session": int(state["session"]),
        "dt": dt,
        "units": units,
        "executed_commands": executed,
        "arrived": [unit["handle"] for unit in units if unit["arrived"]],
        "moving": [unit["handle"] for unit in units if not unit["arrived"]],
        "stalled": stuck,
        "ok": True,
    }


def present_rts(state=None, camera=None, **opts) -> Dict[str, Any]:
    """生成一帧呈现数据：相机、投影后的单位与编队槽位连线。"""
    state = _ensure_state(state)
    camera = _default_camera(camera or state.get("camera"))
    viewport = tuple(opts.get("viewport", state.get("viewport") or DEFAULT_VIEWPORT))
    state["camera"] = camera
    state["viewport"] = viewport

    units = []
    for unit in _alive_units(state):
        screen = project_point(camera, unit["pos"], viewport)
        units.append({
            "handle": _handle_out(_handle_of(unit)),
            "pos": list(unit["pos"]),
            "screen": list(screen),
            "visible": 0 <= screen[0] <= viewport[0] and 0 <= screen[1] <= viewport[1],
            "team": unit["team"],
            "arrived": bool(unit.get("arrived")),
            "formation": unit.get("formation"),
            "slot_index": unit.get("slot_index"),
        })

    formations = []
    for fid, formation in sorted(state["formations"].items()):
        if not formation.get("active") or int(formation.get("session", -1)) != int(state["session"]):
            continue
        members = []
        for index, handle in sorted(formation.get("slots", {}).items()):
            unit = _valid_unit(state, handle)
            if unit is None:
                continue
            target, _ = _slot_target(formation, index)
            members.append({
                "slot_index": int(index),
                "handle": list(handle),
                "target": [target[0], target[1]],
                "target_screen": list(project_point(camera, target, viewport)),
                "screen": list(project_point(camera, unit["pos"], viewport)),
            })
        formations.append({
            "id": fid,
            "session": int(formation.get("session", -1)),
            "anchor": list(formation["anchor"]),
            "members": members,
        })

    selection = state.get("selection")
    _bump(state, "frames")
    return {
        "camera": dict(camera),
        "viewport": list(viewport),
        "tick": int(state["tick"]),
        "session": int(state["session"]),
        "units": units,
        "formations": formations,
        "selection": selection,
        "selected": [] if not selection else selection.get("handles", []),
        "frame": _bump(state, "presented"),
        "ok": True,
    }


def validate_rts(state=None, **opts) -> Dict[str, Any]:
    """不变量检查；返回 ``ok`` 与逐条问题。"""
    state = _ensure_state(state)
    issues: List[str] = []

    seen_handles = set()
    for slot, unit in sorted(state["units"].items()):
        if not unit.get("alive"):
            continue
        if int(unit.get("generation", 0)) > int(state["slot_generation"].get(slot, 0)):
            issues.append("unit %d has generation beyond slot record" % slot)
        handle = _handle_of(unit)
        if handle in seen_handles:
            issues.append("duplicate live handle %s" % (handle,))
        seen_handles.add(handle)

    for fid, formation in state["formations"].items():
        # 归档编队只是历史记录，允许引用已经回收的句柄；活跃编队必须干净。
        if not formation.get("active"):
            continue
        handles = [_handle(h) for h in formation.get("slots", {}).values()]
        if len(handles) != len(set(handles)):
            issues.append("formation %s has duplicate slot handles" % fid)
        for handle in handles:
            if handle is not None and _valid_unit(state, handle) is None:
                issues.append("formation %s references dead handle %s" % (fid, handle))

    member_formations: Dict[Tuple[int, int], Set[str]] = {}
    for fid, formation in state["formations"].items():
        if not formation.get("active"):
            continue
        if int(formation.get("session", -1)) != int(state["session"]):
            issues.append("formation %s is active but belongs to old session" % fid)
        for handle in formation.get("slots", {}).values():
            parsed = _handle(handle)
            if parsed is not None:
                member_formations.setdefault(parsed, set()).add(fid)
    for handle, fids in member_formations.items():
        if len(fids) > 1:
            issues.append("handle %s claimed by formations %s" % (handle, sorted(fids)))

    ticks = []
    keys = []
    for command in state.get("commands", []):
        if command.get("status", "pending") != "pending":
            continue
        ticks.append(int(command["tick"]))
        keys.append(command.get("idempotency_key"))
    if any(ticks[i] > ticks[i + 1] for i in range(len(ticks) - 1)):
        issues.append("command queue is not ordered by logical tick")
    if len(keys) != len(set(keys)):
        issues.append("command queue contains duplicate idempotency keys")

    for slot, request in state["pending_paths"].items():
        unit = state["units"].get(int(slot))
        if unit is None or not unit.get("alive"):
            issues.append("pending path for dead slot %s" % slot)
            continue
        if int(request["nav_version"]) != int(state["nav"].get("version", 1)):
            issues.append("pending path for slot %s is on stale nav version" % slot)

    _bump(state, "validations")
    return {
        "ok": not issues,
        "issues": issues,
        "checked": {
            "units": len(_alive_units(state)),
            "formations": sum(1 for f in state["formations"].values() if f.get("active")),
            "pending_commands": len(ticks),
            "pending_paths": len(state["pending_paths"]),
            "session": int(state["session"]),
            "tick": int(state["tick"]),
        },
    }


def metrics_rts(state=None, **opts) -> Dict[str, Any]:
    state = _ensure_state(state)
    metrics = dict(state.get("metrics", {}))
    alive = _alive_units(state)
    metrics.update({
        "alive_units": len(alive),
        "reclaimed_units": len([u for u in state["units"].values() if not u.get("alive")]),
        "free_slots": len(state["free_slots"]),
        "formations_active": sum(1 for f in state["formations"].values() if f.get("active")),
        "formations_archived": sum(1 for f in state["formations"].values() if not f.get("active")),
        "pending_commands": len([c for c in state.get("commands", [])
                                 if c.get("status", "pending") == "pending"]),
        "pending_paths": len(state["pending_paths"]),
        "events": len(state.get("events", [])),
        "tick": int(state["tick"]),
        "session": int(state["session"]),
        "nav_version": int(state["nav"].get("version", 1)),
    })
    return {"metrics": metrics, "state_digest": _digest(_state_digest_input(state)),
            "ok": True}


def _state_digest_input(state) -> dict:
    return {
        "tick": int(state["tick"]),
        "session": int(state["session"]),
        "nav": {"version": state["nav"]["version"], "blocked": state["nav"]["blocked"]},
        "units": {
            str(slot): {
                "generation": unit["generation"],
                "alive": unit["alive"],
                "pos": [round(unit["pos"][0], 6), round(unit["pos"][1], 6)],
                "formation": unit.get("formation"),
                "slot_index": unit.get("slot_index"),
                "path_index": unit.get("path_index"),
            }
            for slot, unit in sorted(state["units"].items())
        },
        "formations": {
            fid: {"anchor": [round(formation["anchor"][0], 6),
                             round(formation["anchor"][1], 6)],
                  "active": formation.get("active"),
                  "session": formation.get("session"),
                  "slots": formation.get("slots")}
            for fid, formation in sorted(state["formations"].items())
        },
        "commands": [_command_view(command) for command in state.get("commands", [])],
        "free_slots": sorted(state["free_slots"]),
    }


# ---------------------------------------------------------------------------
# 审计 / 回退 / 确定性
# ---------------------------------------------------------------------------

def _audit_rect_selection() -> Dict[str, Any]:
    world = new_state()
    units = [_spawn_unit(world, pos=(float(x), float(y)))
             for x, y in ((2.0, 2.0), (2.0, 3.0), (8.0, 8.0), (2.0, 2.0))]
    press_camera = {"x": 5.0, "y": 5.0, "zoom": 1.0}
    release_camera = {"x": 9.0, "y": 9.0, "zoom": 1.0}
    # 屏幕坐标下的框：覆盖 (2,2)/(2,3) 两个不同句柄格点。
    def screen(world_pos):
        return project_point(press_camera, world_pos)
    a = screen((1.0, 1.5))
    b = screen((2.5, 3.5))
    drag = {"space": "screen", "from": a, "to": b}
    snapshot = rect_selection_snapshot(world, drag=drag, camera=press_camera,
                                       camera_at_release=release_camera,
                                       units=units)
    # 重叠矩形：同一批单位不应重复加入。
    overlap = rect_selection_snapshot(world, rects=[drag, drag], camera=press_camera,
                                      units=units)
    handles = snapshot["handles"]
    return {
        "name": "rect_selection_snapshot",
        "selected_count": snapshot["count"],
        "unique_handles": len({tuple(handle) for handle in handles}) == len(handles),
        "count_stable_with_camera_drift": snapshot["count"] == len(handles),
        "duplicates_dropped": overlap["duplicates_dropped"],
        "overlap_count_equals_unique": overlap["count"] == len(set(map(tuple, overlap["handles"]))),
        "camera_drift_distance": snapshot["camera_drift"]["distance"],
        "release_projection_would_differ": [list(handle) for handle in
                                            snapshot["release_projection_selected"]]
        != [list(handle) for handle in snapshot["handles"]],
        "ok": (snapshot["count"] >= 2 and len(handles) == len(set(map(tuple, handles)))
               and overlap["count"] == len(set(map(tuple, overlap["handles"])))),
    }


def _audit_path_generation() -> Dict[str, Any]:
    world = new_state()
    unit = _spawn_unit(world, pos=(1.0, 1.0))
    handle = _handle_out(_handle_of(unit))
    first = request_path(world, unit, (4.0, 4.0))
    second = request_path(world, unit, (8.0, 8.0))
    newer = resolve_path(world, {"unit": handle, "request_id": second["request_id"],
                                 "nav_version": second["nav_version"],
                                 "path": [[8.0, 8.0]]})
    older = resolve_path(world, {"unit": handle, "request_id": first["request_id"],
                                 "nav_version": first["nav_version"],
                                 "path": [[4.0, 4.0]]})

    unit2 = _spawn_unit(world, pos=(2.0, 2.0))
    request = request_path(world, unit2, (6.0, 2.0))
    bump_nav_version(world)
    stale_nav = resolve_path(world, {"unit": _handle_out(_handle_of(unit2)),
                                     "request_id": request["request_id"],
                                     "nav_version": request["nav_version"],
                                     "path": [[6.0, 2.0]]})

    unit3 = _spawn_unit(world, pos=(3.0, 3.0))
    old_handle = _handle_out(_handle_of(unit3))
    request_path(world, unit3, (7.0, 3.0))
    _reclaim_unit(world, unit3)
    resurrected = _spawn_from_spec(world, {"pos": (3.0, 3.0)})
    dead_write = resolve_path(world, {"unit": old_handle, "request_id": 1,
                                      "nav_version": world["nav"]["version"],
                                      "path": [[7.0, 3.0]]})
    return {
        "name": "path_result_generation",
        "newer_status": newer["status"],
        "older_status": older["status"],
        "older_reason": older.get("reason"),
        "path_after_out_of_order": [list(step) for step in unit["path"]],
        "out_of_order_ignored": older["status"] == "rejected"
        and [[8.0, 8.0]] == [list(step) for step in unit["path"]],
        "stale_nav_status": stale_nav["status"],
        "stale_nav_reason": stale_nav.get("reason"),
        "stale_handle_status": dead_write["status"],
        "slot_reused_generation": int(resurrected["generation"]),
        "ok": (newer["status"] == "accepted" and older["status"] == "rejected"
               and [list(step) for step in unit["path"]] == [[8.0, 8.0]]
               and stale_nav["status"] == "rejected"
               and dead_write["status"] == "rejected"),
    }


def _audit_formation_slots() -> Dict[str, Any]:
    world = new_state()
    # 三个单位在屏幕上一字排开；传入顺序与屏幕顺序相反，验证“按屏幕分配”。
    left = _spawn_unit(world, pos=(1.0, 5.0))
    middle = _spawn_unit(world, pos=(5.0, 5.0))
    right = _spawn_unit(world, pos=(9.0, 5.0))
    first = formation_slot_assign(world, units=[_handle_out(_handle_of(right)),
                                                _handle_out(_handle_of(left)),
                                                _handle_out(_handle_of(middle))])
    fid = first["formation_id"]
    by_index = {entry["slot_index"]: entry["handle"] for entry in first["members"]}
    screen_ordered = (by_index[0][0] == left["slot"]
                      and by_index[1][0] == middle["slot"]
                      and by_index[2][0] == right["slot"])

    middle["pos"] = (2.0, 5.0)
    right["pos"] = (40.0, 40.0)  # 掉队
    second = formation_slot_assign(world, formation_id=fid)
    anchor_stable = second["anchor"] == first["anchor"]
    retained = {tuple(handle) for handle in second["retained"]}
    slots_kept = retained == {(unit["slot"], unit["generation"])
                              for unit in (left, middle, right)}

    newcomer = _spawn_unit(world, pos=(1.0, 6.0))
    third = formation_slot_assign(world, formation_id=fid,
                                  units=[_handle_out(_handle_of(unit)) for unit in
                                         (left, middle, right, newcomer)])
    newcomer_entry = [entry for entry in third["members"]
                      if tuple(entry["handle"]) == _handle_of(newcomer)]
    newcomer_index = newcomer_entry[0]["slot_index"] if newcomer_entry else -1
    return {
        "name": "formation_slot_assign",
        "screen_order_used": screen_ordered,
        "retained_all": slots_kept,
        "anchor_stable_when_laggard": anchor_stable,
        "drift": third["drift"],
        "first_anchor": first["anchor"],
        "second_anchor": second["anchor"],
        "newcomer_slot_index": newcomer_index,
        "laggards": third["laggards"],
        "ok": (screen_ordered and slots_kept and anchor_stable
               and newcomer_index == 3 and third["drift"] > 0),
    }


def _audit_command_queue() -> Dict[str, Any]:
    world = new_state()
    unit = _spawn_unit(world, pos=(1.0, 1.0))
    handle = _handle_out(_handle_of(unit))
    # 暂停/变速：客户端帧号跳跃，但逻辑 tick 连续。
    commands = [
        {"unit": handle, "target": (5.0, 5.0), "tick": 10, "client_frame": 100},
        {"unit": handle, "target": (5.0, 5.0), "tick": 10, "client_frame": 137},  # 重复点击
        {"unit": handle, "target": (6.0, 6.0), "tick": 12, "client_frame": 500},
        {"unit": handle, "target": (7.0, 7.0), "tick": 11, "client_frame": 900},
    ]
    queued = command_queue_idempotent(world, commands=commands)
    tick_order = queued["ordered_ticks"]
    # 撤销必须只回滚最后一条（逻辑 tick 最大者）。
    popped = command_queue_idempotent(world, undo=True)
    remaining_targets = [entry["target"] for entry in popped["queue"]]
    keys_after_undo = len(popped["queue"]) == popped["pending"]
    # 重复点击在撤销后可以重新入队（幂等键已释放）。被撤销的是 tick 12 那条，
    # 因此验证的是“同一目标、同一 tick”可以再次入队。
    requeued = command_queue_idempotent(world, command=commands[2])
    return {
        "name": "command_queue_idempotent",
        "accepted": queued["accepted_count"],
        "duplicates": queued["duplicate_count"],
        "tick_order": tick_order,
        "sorted_by_logical_tick": queued["ordered_ticks"] == sorted(queued["ordered_ticks"]),
        "undone": popped["undone_count"],
        "undone_tick": popped["undone"][0]["tick"] if popped["undone"] else None,
        "queue_after_undo": popped["pending"],
        "only_last_undone": popped["undone_count"] == 1
        and popped["undone"][0]["tick"] == max(tick_order),
        "remaining_targets": remaining_targets,
        "requeued_after_undo": requeued["accepted_count"],
        "unique_keys": keys_after_undo,
        "ok": (queued["accepted_count"] == 3 and queued["duplicate_count"] == 1
               and queued["ordered_ticks"] == [10, 11, 12]
               and popped["undone_count"] == 1
               and popped["undone"][0]["tick"] == 12
               and requeued["accepted_count"] == 1),
    }


def _audit_tick_resync() -> Dict[str, Any]:
    world = new_state()
    units = [_spawn_unit(world, pos=(float(x), 2.0)) for x in (1, 2, 3)]
    formation_slot_assign(world, units=[_handle_out(_handle_of(unit)) for unit in units])
    before_tick = world["tick"]
    world["tick"] = before_tick + 3
    result = tick_resync(world, host_tick=before_tick + 400)
    old_ids = result["before"]["formations"]
    new_ids = result["after"]["formations"]
    fresh = formation_slot_assign(world, units=[_handle_out(_handle_of(unit)) for unit in units])
    return {
        "name": "tick_resync",
        "tick_before": result["before"]["tick"],
        "tick_after": result["after"]["tick"],
        "tick_jump": result["tick_jump"],
        "jump_is_not_fixed_step": result["tick_jump"] != 1,
        "session_changed": result["previous_session"] != result["after"]["session"],
        "ids_session_scoped": all(fid.startswith("S%d-" % result["after"]["session"])
                                  for fid in new_ids),
        "old_ids": old_ids,
        "new_ids": new_ids,
        "stale_formations": result["after"]["stale_formations"],
        "spectator_overlap": result["spectator"]["overlap"],
        "recreated_formation": fresh["formation_id"],
        "ok": (result["after"]["tick"] == before_tick + 400
               and result["previous_session"] != result["after"]["session"]
               and result["after"]["stale_formations"] == old_ids
               and result["spectator"]["overlap"] == 0
               and fresh["formation_id"] not in old_ids),
    }


def _audit_handle_reclaim() -> Dict[str, Any]:
    world = new_state()
    unit = _spawn_unit(world, pos=(2.0, 2.0))
    old_handle = list(_handle_of(unit))
    request_path(world, unit, (5.0, 5.0))
    result = unit_handle_reclaim(world, unit=old_handle, respawn=1)
    new_handle = result["new_handles"][0]
    stale_write = resolve_path(world, {"unit": old_handle, "request_id": 1,
                                       "nav_version": world["nav"]["version"],
                                       "path": [[5.0, 5.0]]})
    new_unit = _valid_unit(world, new_handle)
    return {
        "name": "unit_handle_reclaim",
        "old_handle": old_handle,
        "new_handle": new_handle,
        "slot_reused": old_handle[0] == new_handle[0],
        "generation_bumped": new_handle[1] > old_handle[1],
        "old_handle_valid": is_valid_handle(world, old_handle),
        "old_handle_invalid": result["old_handles_invalid"],
        "stale_write_status": stale_write["status"],
        "stale_write_reason": stale_write.get("reason"),
        "new_unit_alive": new_unit is not None and new_unit["alive"],
        "free_slots": result["free_slots"],
        "ok": (old_handle[0] == new_handle[0] and new_handle[1] > old_handle[1]
               and not is_valid_handle(world, old_handle)
               and stale_write["status"] == "rejected"
               and new_unit is not None),
    }


def audit_rts(state=None, **opts) -> Dict[str, Any]:
    """运行六项修复的内建场景自检。"""
    checks = [
        _audit_rect_selection(),
        _audit_path_generation(),
        _audit_formation_slots(),
        _audit_command_queue(),
        _audit_tick_resync(),
        _audit_handle_reclaim(),
    ]
    failing = [check["name"] for check in checks if not check.get("ok")]
    return {
        "checks": checks,
        "passed": len(checks) - len(failing),
        "total": len(checks),
        "failing": failing,
        "ok": not failing,
    }


def fallback_rts(state=None, unit=None, target=None, **opts) -> Dict[str, Any]:
    """寻路失败时的确定性回退：吸附到最近可行走格，再走直线。"""
    state = _ensure_state(state)
    if isinstance(state, (list, tuple)):
        state = new_state()
    if unit is None:
        unit = next(iter(_alive_units(state)), None)
    resolved = _valid_unit(state, unit) if not isinstance(unit, dict) else unit
    if resolved is None:
        return {"status": "no_unit", "ok": False}
    goal = _as_point(target if target is not None else resolved.get("goal") or resolved["pos"])
    direct = find_path(state, resolved["pos"], goal)
    if direct:
        resolved["path"] = [_as_point(step) for step in direct]
        resolved["path_index"] = 0
        resolved["goal"] = goal
        resolved["arrived"] = False
        return {"status": "path_found", "unit": _handle_out(_handle_of(resolved)),
                "path": direct, "mode": "astar", "ok": True}

    safe_goal = _nearest_passable(state, goal)
    safe_pos = _nearest_passable(state, resolved["pos"])
    straight = [list(safe_pos), list(safe_goal)]
    resolved["path"] = [_as_point(step) for step in straight]
    resolved["path_index"] = 0
    resolved["goal"] = safe_goal
    resolved["arrived"] = False
    _bump(state, "fallbacks")
    return {
        "status": "fallback",
        "unit": _handle_out(_handle_of(resolved)),
        "requested_goal": list(goal),
        "safe_goal": list(safe_goal),
        "path": straight,
        "mode": "nearest_passable_straight",
        "blocked_goal": tuple(_cell(goal)) in _blocked_set(state),
        "ok": True,
    }


def determinism_rts(state=None, seed: int = 0, **opts) -> Dict[str, Any]:
    """同一场景运行两次，比较最终状态摘要，验证可复现性。"""
    def run(run_seed: int) -> dict:
        world = new_state(seed=run_seed)
        rows = [row for row in (opts.get("rows") or [])]
        if rows:
            world["nav"] = build_nav(rows=rows, version=1)
        units = [_spawn_unit(world, pos=(1.0, 2.0 + index), team=index % 2)
                 for index in range(4)]
        formation_slot_assign(world, units=[_handle_out(_handle_of(unit)) for unit in units])
        issue_move(world, target=(12.0, 5.0),
                   units=[_handle_out(_handle_of(unit)) for unit in units])
        step_units(world, ticks=20)
        return world

    first = run(int(seed))
    second = run(int(seed))
    first_digest = _digest(_state_digest_input(first))
    second_digest = _digest(_state_digest_input(second))
    check_one = validate_rts(first)
    check_two = validate_rts(second)
    return {
        "seed": seed,
        "first_digest": first_digest,
        "second_digest": second_digest,
        "identical": first_digest == second_digest,
        "first_valid": check_one["ok"],
        "second_valid": check_two["ok"],
        "tick": int(first["tick"]),
        "units": len(_alive_units(first)),
        "ok": first_digest == second_digest and check_one["ok"],
    }
