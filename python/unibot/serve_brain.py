"""Serve the Brain Router (engram) submission on its own port.

Kept deliberately separate from unibot/serve.py so the MuscleMemorySubmission
servers already running on 8765-8772 are never touched. Same process-per-port
pattern (template Approach 1); the router adds only pure-Python sign logic and
lazily cached ~200-450 KB engrams on top of the same CPU-resident transformer,
so latency stays flat.

    UNIBOT_SUBMISSION_TOKEN=<token> python -m unibot.serve_brain 8790

Environment knobs:
    UNIBOT_CONTACT_SUPERVISOR=0   disable grasp verification (raw engram dispatch)
    UNIBOT_FLIGHT_RECORD=0        disable episode flight recording
"""

import logging
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "third_party" / "unibot_submission"))

from policy.web_policy import (  # noqa: E402
    CloseCode,
    ConnectionClosed,
    PolicyService,
    _Channel,
)

from unibot.brain.submission import BrainRouterSubmission  # noqa: E402

log = logging.getLogger(__name__)


def _summarize_flight(path) -> None:
    """Log a compact one-line summary of a flushed flight record."""
    if path is None:
        return
    try:
        recs = []
        with open(path) as fh:
            header = None
            for i, line in enumerate(fh):
                if i == 0:
                    header = line
                    continue
                recs.append(line)
        import json
        hdr = json.loads(header) if header else {}
        rows = [json.loads(r) for r in recs]
        if not rows:
            return
        holds = sum(1 for r in rows if r.get("sign") == "CONTACT_VERIFIED")
        releases = sum(1 for r in rows if r.get("sign") == "PLACE_AND_RELEASE")
        phases = [int(r.get("ph", 0)) for r in rows]
        # phase runs: [phase, start_step]
        runs = []
        for idx, p in enumerate(phases):
            if not runs or runs[-1][0] != p:
                runs.append([p, idx])
        models = []
        for r in rows:
            m = r.get("model")
            if m and (not models or models[-1] != m):
                models.append(m)
        itv = sum(1 for r in rows if r.get("itv"))
        log.info(
            "flight summary task=%s steps=%d max_phase=%d holds=%d releases=%d interventions=%d phase_runs=%s models=%s file=%s",
            hdr.get("task"), len(rows), max(phases), holds, releases, itv, runs, models, path,
        )
    except Exception as e:  # noqa: BLE001 - never break serving over log summary
        log.info("flight summary failed for %s: %s", path, e)


class BrainPolicyService(PolicyService):
    """Per-connection session isolation + automatic flight-log flush on disconnect."""

    async def _on_connection(self, socket) -> None:
        who = socket.remote_address
        log.info("client %s connected", who)
        channel = _Channel()
        session = (
            self._policy.spawn_session()
            if hasattr(self._policy, "spawn_session")
            else self._policy
        )
        def _reset(_req):
            out = session.reset()
            if isinstance(out, dict) and out.get("flight"):
                _summarize_flight(out["flight"])
            return out

        routes = {
            "get_action": lambda req: session.get_action(req["obs"]),
            "policy_reset": _reset,
        }

        await socket.send(channel.freeze(self._metadata))
        prev_a0 = {"arm": None}

        def _motion(reply):
            try:
                la = np.asarray(reply["action.left_arm"], np.float32)
                ra = np.asarray(reply["action.right_arm"], np.float32)
                lg = np.asarray(reply["action.left_gripper"], np.float32)
                rg = np.asarray(reply["action.right_gripper"], np.float32)
                cur = np.concatenate([la[0, :7], ra[0, :7]])
                if prev_a0["arm"] is None:
                    move = 0.0
                else:
                    move = float(np.mean(np.abs(cur - prev_a0["arm"])))
                prev_a0["arm"] = cur
                return move, float(np.mean(lg[0])), float(np.mean(rg[0]))
            except Exception:
                return None, None, None

        try:
            async for frame in socket:
                request = channel.thaw(frame)
                kind = request.get("type")
                route = routes.get(kind)
                if route is None:
                    raise ValueError(f"unrecognized request type: {kind!r}")
                reply = route(request)
                if kind == "get_action":
                    move, lg, rg = _motion(reply)
                    st = session.router.step_count
                    if st == 1 or st % 10 == 0:
                        info = session.last_info
                        sup = info.get("supervisor") or {}
                        l = sup.get("left") or {}
                        r = sup.get("right") or {}
                        sg = info.get("subgoals") or {}
                        br = info.get("brain") or {}
                        stages = ",".join(
                            f"{s.get('id')}:{s.get('status')}"
                            for s in (sg.get("stages") or [])
                        )
                        log.info(
                            "client %s step=%d task=%s phase=%s sign=%s model=%s "
                            "conf=%.2f vision=%s lw=%s rw=%s hold=%s pts=%s/%s "
                            "move=%s lcmd=%s rcmd=%s stages=[%s] servo=%s",
                            who,
                            st,
                            info.get("task"),
                            info.get("phase"),
                            info.get("sign"),
                            info.get("model"),
                            float(info.get("confidence") or 0.0),
                            bool(br.get("vision_used")),
                            l.get("held_width"),
                            r.get("held_width"),
                            sup.get("holding"),
                            sg.get("achieved_points"),
                            sg.get("total_points"),
                            None if move is None else round(move, 4),
                            None if lg is None else round(lg, 2),
                            None if rg is None else round(rg, 2),
                            stages,
                            br.get("color_servo"),
                        )
                await socket.send(channel.freeze(reply))
        except ConnectionClosed:
            log.info(
                "client %s disconnected (steps=%d, task=%s)",
                who,
                session.router.step_count,
                session.router.bundle.task if session.router.bundle else None,
            )
        except Exception:
            await socket.send(traceback.format_exc())
            await socket.close(
                code=CloseCode.INTERNAL_ERROR,
                reason="server-side failure; traceback in the previous frame",
            )
            raise
        finally:
            flight = session.router.recorder.flush()
            if flight is not None:
                log.info("flushed flight record: %s", flight)
                _summarize_flight(flight)


def main(host: str = "0.0.0.0", port: int = 8790) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [brain-serve] %(message)s")
    policy = BrainRouterSubmission()
    print(f"Serving BrainRouterSubmission on ws://{host}:{port}")
    BrainPolicyService(policy, host=host, port=port).run_forever()


if __name__ == "__main__":
    main(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8790)
