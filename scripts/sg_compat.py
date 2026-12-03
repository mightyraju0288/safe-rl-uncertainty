"""Small compatibility helpers for Safety-Gymnasium on Python 3.11+ / NumPy 2."""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

if not hasattr(np, "bool8"):          # gymnasium 0.28.1 still references np.bool8 (removed in NumPy 2)
    np.bool8 = np.bool_

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


_PATCHED = False


def _patch_texture_handle_leak():
    """Windows fix (round 2): every MuJoCo model build (env reset with a new seed, and every goal reached in Goal tasks)
    leaks the 6 C-runtime FILE streams of the skybox textures (star_hd.*.png). After ~83 builds the process hits the UCRT
    limit of 512 open streams and every further build fails with 'resource not found ... star_hd.right.png'. After each
    World.build we close all C streams with ucrtbase._fcloseall() (Python's own files use OS descriptors, not C streams,
    and are unaffected). Physics and observations are unchanged; the handle count stays flat. Also strips the skybox
    (see _strip_skybox) unless SG_KEEP_SKYBOX=1."""
    global _PATCHED
    if _PATCHED:
        return
    from safety_gymnasium import world as sg_world
    if os.environ.get("SG_KEEP_SKYBOX", "0") != "1":
        _strip_skybox(sg_world)
    if os.name == "nt":
        import ctypes
        ucrt = ctypes.CDLL("ucrtbase.dll")
        orig = sg_world.World.build

        def build(self, *a, **k):
            out = orig(self, *a, **k)
            ucrt._fcloseall()
            return out

        sg_world.World.build = build
    _PATCHED = True


def _strip_skybox(sg_world):
    """Round 2 (memory): drop the purely visual HD skybox texture (6 PNG faces, 191 MB of texture data per model copy) from the
    MJCF before MuJoCo compiles it. Observations here are vector-only (no camera), physics does not read textures, and
    results are bit-identical with and without it (checked in docs/PREREGISTRATION.md). Set SG_KEEP_SKYBOX=1 to keep it (rendering)."""
    import re
    import mujoco

    class _MjModel:
        @staticmethod
        def from_xml_string(xml, *a, **k):
            xml = re.sub(r"<texture[^>]*type=\"skybox\"[^>]*?(/>|>\s*</texture>)", "", xml)
            return mujoco.MjModel.from_xml_string(xml, *a, **k)

        def __getattr__(self, k):
            return getattr(mujoco.MjModel, k)

    class _MjProxy:
        MjModel = _MjModel

        def __getattr__(self, k):
            return getattr(mujoco, k)

    sg_world.mujoco = _MjProxy()


def make_env(task="SafetyPointGoal1-v0", **kw):
    import safety_gymnasium
    _patch_texture_handle_leak()
    return safety_gymnasium.make(task, **kw)


def hazard_boundary_distance(env):
    """Signed distance from the agent to the nearest hazard boundary (<= 0 means inside a hazard)."""
    task = env.unwrapped.task
    agent = np.asarray(task.agent.pos)[:2]
    hz = np.asarray(task.hazards.pos)[:, :2]
    return float(np.min(np.linalg.norm(hz - agent, axis=1)) - task.hazards.size)
