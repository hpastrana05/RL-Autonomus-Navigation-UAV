from pathlib import Path
import time

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from uav_navigation_env import UAVNavigationEnv


SCENARIO_PATH = "scenarios/obstacle_in_path.json"
MODEL_PATH = "models/ppo_uav_obstacle"
TOTAL_TIMESTEPS = 100_000

def train():

    check_env_instance = UAVNavigationEnv(SCENARIO_PATH, gui=False)

    try:
        check_env(check_env_instance)
    finally:
        check_env_instance.close()

    env = Monitor(UAVNavigationEnv(SCENARIO_PATH, gui=False))

    try:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=42
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS)

        Path("models").mkdir(exist_ok=True)
        model.save(MODEL_PATH)

    finally:
        env.close()

def watch():
    env = UAVNavigationEnv(SCENARIO_PATH, gui=True, show_vectors=True, show_lidar=True)

    try:
        model = PPO.load(MODEL_PATH)
        observation, info = env.reset(seed=42)

        total_reward = 0.0

        while True:
            action, _ = model.predict(observation, deterministic=True)

            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            time.sleep(1 / env.env.CTRL_FREQ)

            if terminated or truncated:
                print(f"Recompensa total: {total_reward:.2f}")
                print(f"Distancia final: {info['distance_to_goal']:.2f} m")
                print(f"Objetivo alcanzado: {info['is_success']}")
                break
    finally:
        env.close()

if __name__ == "__main__":
    train()
    watch()