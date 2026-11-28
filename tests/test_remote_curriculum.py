import unittest
from dataclasses import dataclass

from remote.train_g1_curriculum import resolved_env_snapshot


@dataclass
class Terrain:
    num_envs: int = 1
    env_spacing: float = 2.0
    terrain_type: str = "plane"


@dataclass
class Scene:
    num_envs: int
    env_spacing: float
    terrain: Terrain | None


@dataclass
class Environment:
    scene: Scene
    decimation: int = 4


class RemoteCurriculumTests(unittest.TestCase):
    def test_environment_snapshot_resolves_terrain_without_mutating_config(self) -> None:
        terrain = Terrain()
        env = Environment(Scene(512, 3.0, terrain))
        self.assertEqual(resolved_env_snapshot(env), {
            "scene": {"num_envs": 512, "env_spacing": 3.0, "terrain": {
                "num_envs": 512, "env_spacing": 3.0, "terrain_type": "plane",
            }},
            "decimation": 4,
        })
        self.assertEqual(terrain, Terrain())

    def test_environment_snapshot_preserves_missing_terrain(self) -> None:
        env = Environment(Scene(8, 2.0, None))
        self.assertIsNone(resolved_env_snapshot(env)["scene"]["terrain"])
