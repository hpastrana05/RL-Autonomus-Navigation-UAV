import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from obstacle_builder import create_box_obstacle
from scenario_loader import load_scenario
from sensors import LidarSensor


class UAVNavigationEnv(gym.Env):
    def __init__(
        self,
        scenario_path,
        gui=False,
        pyb_freq=240,
        ctrl_freq=60,
    ):
        super().__init__()

        # Carga el escenario
        self.scenario = load_scenario(scenario_path)

        self.start_position = np.asarray(
            self.scenario["start"]["position"],
            dtype=np.float64
        )

        self.start_orientation = np.asarray(
            self.scenario["start"]["orientation"],
            dtype=np.float64
        )

        self.goal_position = np.asarray(
            self.scenario["end"],
            dtype=np.float64
        )

        self.max_time = self.scenario["max_time"]
        self.max_steps = int(self.max_time * ctrl_freq)

        self.goal_tolerance = 0.15
        self.current_step = 0
        self.previous_distance = None

        # Creates the enviroment of the simulation
        self.env = VelocityAviary(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            initial_xyzs=self.start_position.reshape(1, 3),
            initial_rpys=self.start_orientation.reshape(1, 3),
            physics=Physics.PYB,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
        )


        self.lidar_range = 0.5
        self.lidar_ray_count = 36
        self.lidar_elevation_angles = (
            -np.pi / 6,
            0.0,
            np.pi/6
        )

        self.lidar = None
        
        # Creates the actions and the observations input
        self.action_space = spaces.Box(
            low=self.env.action_space.low[0],
            high=self.env.action_space.high[0],
            dtype=np.float32
        )

        lidar_size = self.lidar_ray_count * len(self.lidar_elevation_angles)
        
        self.observation_space = spaces.Box(
            low=np.concatenate([
                np.full(7, -np.inf),
                np.zeros(lidar_size),
            ]).astype(np.float32),
            high=np.concatenate([
                np.full(7, np.inf),
                np.full(lidar_size, self.lidar_range),
            ]).astype(np.float32),
            dtype=np.float32,
        )

        self.obstacle_ids = []

    def _create_lidar(self):
        self.lidar = LidarSensor(
            pybullet_client=self.env.getPyBulletClient(),
            drone_id=self.env.getDroneIds()[0],
            max_range=self.lidar_range,
            ray_count=self.lidar_ray_count,
            elevation_angles= self.lidar_elevation_angles,
            min_range=0.1,
            debug=False
        )
    
    def _create_obstacles(self):
        """Adds obstacles to enviroment"""
        client_id = self.env.getPyBulletClient()
        self.obstacle_ids = []

        for obstacle in self.scenario["obstacles"]:
            obstacle_id = create_box_obstacle(
                client_id,
                obstacle["position"],
                obstacle["half_extents"],
                obstacle.get("color", [1.0, 0.0, 0.0, 1.0]),
            )
            self.obstacle_ids.append(obstacle_id)

    def _get_observation(self, drone_state):
        position = drone_state[0, 0:3]
        height = position[2:3]
        quaternion = drone_state[0, 3:7]
        velocity = drone_state[0, 10:13]

        direction_to_goal = self.goal_position - position

        detections = self.lidar.scan(position, quaternion)

        lidar_distances = np.array(
            [detection["distance"] for detection in detections],
            dtype=np.float32
        )
        
        return np.concatenate(
            [height, direction_to_goal, velocity, lidar_distances]
        ).astype(np.float32)

    def _calculate_reward(self, progress, goal_reached, collision):
        progress_reward = 5.0 * progress
        time_penalty = -0.001

        reward = progress_reward + time_penalty

        if goal_reached:
            reward += 10.0

        if collision:
            reward -= 10.0

        return float(reward)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        drone_state, info = self.env.reset(seed=seed, options=options)

        self._create_obstacles()
        self._create_lidar()

        self.current_step = 0
        self.previous_distance = np.linalg.norm(
            self.goal_position - drone_state[0, 0:3]
        )

        return self._get_observation(drone_state), info
    
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        drone_state, _, _, _, info = self.env.step(action.reshape(1,4))

        self.current_step += 1

        position = drone_state[0, 0:3]
        distance = np.linalg.norm(self.goal_position - position)

        progress = self.previous_distance - distance
        self.previous_distance = distance

        goal_reached = bool(distance < self.goal_tolerance)
        collision = False

        reward = self._calculate_reward(progress, goal_reached, collision)
        
        terminated = goal_reached or collision
        truncated = bool(self.current_step >= self.max_steps)

        if terminated:
            reward += 10.0

        info = {
            **info,
            "distance_to_goal": float(distance),
            "is_success": terminated,
            "collision": collision
        }

        return (
            self._get_observation(drone_state),
            reward,
            terminated,
            truncated,
            info
        )

    def close(self):
        self.env.close()