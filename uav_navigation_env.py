import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from sympy.printing.pretty.pretty_symbology import line_width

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
        drone_radius=0.06,
        preferred_margin=0.35,
        goal_tolerance=0.15,
        show_vectors=False,
        show_lidar=False,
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


        self.drone_radius = drone_radius
        self.preferred_margin = preferred_margin
        self.preferred_clearance = self.drone_radius + self.preferred_margin
        
        self.proximity_penalty_weight = 0.01
        
        self.goal_tolerance = goal_tolerance
        self.current_step = 0
        self.previous_distance = None

        self.show_vectors = show_vectors and gui
        self.show_lidar = show_lidar and gui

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
        self.velocity_debug_id = -1
        self.command_debug_id = -1

    def _create_lidar(self):
        self.lidar = LidarSensor(
            pybullet_client=self.env.getPyBulletClient(),
            drone_id=self.env.getDroneIds()[0],
            max_range=self.lidar_range,
            ray_count=self.lidar_ray_count,
            elevation_angles= self.lidar_elevation_angles,
            min_range=0.1,
            debug=self.show_lidar
        )

    def _scan_lidar(self, drone_state):
        position = drone_state[0, 0:3]
        quaternion = drone_state[0, 3:7]

        return self.lidar.scan(position, quaternion)
    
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

    def _draw_vector(self, debug_id, position, vector, color, scale=0.4):
        position = np.asarray(position, dtype=float)
        vector = np.asarray(vector, dtype=float)

        vector_end = position + vector * scale

        return p.addUserDebugLine(
            position,
            vector_end,
            lineColorRGB=color,
            lineWidth=3,
            replaceItemUniqueId=debug_id,
            physicsClientId=self.env.getPyBulletClient()
        )

    def _draw_debug_vectors(self, drone_state, action):
        if not self.show_vectors:
            return

        position = drone_state[0, 0:3]
        current_velocity = drone_state[0, 10:13]

        direction = action[:3]
        direction_norm = np.linalg.norm(direction)

        if direction_norm > 0:
            commanded_velocity = (
                direction / direction_norm
                * abs(action[3])
                * self.env.SPEED_LIMIT
            )
        else:
            commanded_velocity = np.zeros(3)

        self.velocity_debug_id = self._draw_vector(
            self.velocity_debug_id,
            position,
            current_velocity,
            color=(0.0, 0.0, 1.0)
        )

        self.command_debug_id = self._draw_vector(
            self.command_debug_id,
            position,
            commanded_velocity,
            color=(1.0, 1.0, 0.0)
        )

    def _has_collision(self):
        client_id = self.env.getPyBulletClient()
        drone_id = self.env.getDroneIds()[0]

        for obstacle_id in self.obstacle_ids:
            contacts = p.getContactPoints(
                bodyA=drone_id,
                bodyB=obstacle_id,
                physicsClientId=client_id,
            )

            if contacts:
                return True

        return False
        
    def _get_observation(self, drone_state, detections):
        position = drone_state[0, 0:3]
        height = position[2:3]        
        velocity = drone_state[0, 10:13]

        direction_to_goal = self.goal_position - position

        lidar_distances = np.array(
            [detection["distance"] for detection in detections],
            dtype=np.float32
        )
        
        return np.concatenate(
            [height, direction_to_goal, velocity, lidar_distances]
        ).astype(np.float32)

    def _proximity_penalty(self, detections):
        obstacle_distances = [
            detection["distance"] for detection in detections if detection["obstacle_id"] in self.obstacle_ids
        ]

        if not obstacle_distances:
            return 0.0

        closest_distance = min(obstacle_distances)

        proximity = np.clip(
            (self.preferred_clearance - closest_distance)
            / self.preferred_clearance,
            0.0,
            1.0
        )

        return float(self.proximity_penalty_weight * proximity)
    
    def _calculate_reward(self, progress, goal_reached, collision, detections):
        progress_reward = 5.0 * progress
        time_penalty = 0.001

        proximity_penalty = self._proximity_penalty(detections)

        reward = progress_reward - time_penalty - proximity_penalty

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

        detections = self._scan_lidar(drone_state)
        observation = self._get_observation(drone_state, detections)
        
        return observation, info
    
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        drone_state, _, _, _, info = self.env.step(action.reshape(1,4))
        self._draw_debug_vectors(drone_state, action)

        self.current_step += 1

        position = drone_state[0, 0:3]
        distance = np.linalg.norm(self.goal_position - position)

        progress = self.previous_distance - distance
        self.previous_distance = distance

        goal_reached = bool(distance < self.goal_tolerance)
        collision = self._has_collision()

        detections = self._scan_lidar(drone_state)


        reward = self._calculate_reward(progress, goal_reached, collision, detections)
        
        terminated = goal_reached or collision
        truncated = bool(self.current_step >= self.max_steps)
        
        info = {
            **info,
            "distance_to_goal": float(distance),
            "is_success": goal_reached,
            "collision": collision
        }



        return (
            self._get_observation(drone_state, detections),
            reward,
            terminated,
            truncated,
            info
        )

    def close(self):
        self.env.close()