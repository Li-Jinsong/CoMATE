from typing import Type, cast
import os

from dotenv import load_dotenv

load_dotenv()

# A local Agentica server is addressed by ``S_M_BASE_URL`` and accepts requests
# without a platform key. A hosted key would send the SDK to the hosted platform
# instead, so it is dropped whenever a local server is configured.
if os.environ.get("S_M_BASE_URL", "").strip():
    os.environ.pop("AGENTICA_API_KEY", None)
    os.environ.pop("AGENTICA_BASE_URL", None)

from .agent import Agent, Playback
from .recorder import Recorder
from .swarm import Swarm
from .templates.agentica import Arcgentica

AVAILABLE_AGENTS: dict[str, Type[Agent]] = {
    cls.__name__.lower(): cast(Type[Agent], cls)
    for cls in Agent.__subclasses__()
    if cls.__name__ != "Playback"
}

# Every recorded run is also a playable agent name.
for rec in Recorder.list():
    AVAILABLE_AGENTS[rec] = Playback

__all__ = [
    "Agent",
    "Arcgentica",
    "AVAILABLE_AGENTS",
    "Playback",
    "Recorder",
    "Swarm",
]
