"""Run the Portrait cell through Viam: start viam-server with the nsdub:portrait-sim module (local), call
DoCommand draw on the artist service, print PASS or FAIL. Usage: uv run python viam_check.py [photo]"""

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from viam.robot.client import RobotClient
from viam.services.generic import Generic

ROOT = Path(__file__).resolve().parent
PORT = 8097


async def main():
    exe = shutil.which("viam-server")
    if not exe:
        sys.exit("Install viam-server: brew tap viamrobotics/brews && brew install viam-server")
    cfg = json.loads((ROOT / "viam" / "machine.json").read_text())
    cfg["modules"][0]["executable_path"] = str(ROOT / "module.sh")
    tmp = Path(tempfile.mkdtemp()) / "machine.json"
    tmp.write_text(json.dumps(cfg))
    (ROOT / "out").mkdir(exist_ok=True)
    log = open(ROOT / "out" / "viam-server.log", "w")
    proc = subprocess.Popen([exe, "-config", str(tmp)], stdout=log, stderr=subprocess.STDOUT)
    try:
        from viam.rpc.dial import DialOptions

        opts = RobotClient.Options(dial_options=DialOptions(insecure=True, disable_webrtc=True))
        robot = None
        for _ in range(90):
            try:
                robot = await RobotClient.at_address(f"localhost:{PORT}", opts)
                if any(n.name == "artist" for n in robot.resource_names):
                    break
                await robot.close()
                robot = None
            except Exception:
                pass
            time.sleep(1)
        if robot is None:
            sys.exit("viam-server did not serve the artist service; see out/viam-server.log")
        artist = Generic.from_robot(robot, "artist")
        cmd = {"command": "draw"}
        if len(sys.argv) > 1:
            cmd["photo"] = str(Path(sys.argv[1]).resolve())
        r = await artist.do_command(cmd, timeout=600)
        await robot.close()
        print(json.dumps(r, indent=2))
        print("PASS" if r.get("pass") else "FAIL")
        return 0 if r.get("pass") else 1
    finally:
        proc.terminate()
        proc.wait(15)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
