from typing import Annotated
from tooldef import tool, Path, P, Settings, S

class ImageSettings(Settings):
    model: Annotated[str, S("image.model")] = "image"

@tool(native=True, effect="infer", targets={"python"})
def image(prompt: str, cfg: ImageSettings, size: Annotated[str, P(pattern=r"^[0-9]+(x[0-9]+)?$", help="N or WxH")] = "512",
          steps: Annotated[int | None, P(min=1)] = None, transparent: bool = False,
          sprite: Annotated[int | None, P(min=1)] = None) -> Path:
    """Make a picture. Runs the vendor CLI, which loads the model and renders."""
    ...
