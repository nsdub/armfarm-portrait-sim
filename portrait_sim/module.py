"""The Viam module: a generic service, nsdub:portrait-sim:artist, that runs the Portrait cell in MuJoCo.

DoCommand {"command": "draw", "photo": "/path/to/face.jpg"} (no photo: the bundled sample face) plans the
strokes, draws them with the simulated arm, writes the drawing beside the photo, and answers
{"pass": bool, "worst_xy_mm", "worst_z_mm", "points", "strokes", "drawing": path, "side_by_side": path}.
DoCommand {"command": "reset"} puts the arm back home.
"""

import asyncio
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional, Sequence

import cv2
from typing_extensions import Self
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes

from . import demo, portrait, sim


class Artist(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("nsdub", "portrait-sim"), "artist")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[Any, ResourceBase]) -> Self:
        self = super().new(config, dependencies)
        self.out = Path(config.attributes.fields["out_dir"].string_value or demo.OUT) \
            if "out_dir" in config.attributes.fields else demo.OUT
        self.cell = sim.Cell()
        self.lock = asyncio.Lock()
        return self

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None,
                         **kwargs) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            self.cell.reset()
            return {"ok": True}
        if cmd != "draw":
            return {"error": f"unknown command {cmd!r}: use draw or reset"}
        async with self.lock:
            return await asyncio.to_thread(self._draw, command.get("photo") or str(demo.SAMPLE))

    def _draw(self, photo_path):
        photo = cv2.imread(str(photo_path))
        if photo is None:
            return {"error": f"cannot read {photo_path}"}
        self.cell.reset()
        strokes, _ = portrait.portrait_strokes(photo, demo.WIDTH_MM, demo.MAX_POINTS)
        ink, samples = sim.draw(self.cell, strokes)
        ok, stats = sim.judge(samples)
        self.out.mkdir(parents=True, exist_ok=True)
        drawing = demo.ink_image(ink)
        cv2.imwrite(str(self.out / "drawing.png"), drawing)
        cv2.imwrite(str(self.out / "side_by_side.png"), demo.side_by_side(photo, drawing))
        return {"pass": ok, "strokes": len(strokes), **stats, "drawing": str(self.out / "drawing.png"),
                "side_by_side": str(self.out / "side_by_side.png")}

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        return [], []


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
