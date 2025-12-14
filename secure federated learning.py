import asyncio
import platform
import tensorflow as tf
import numpy as np
import random
import psutil
import time
import gc
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from collections import deque
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, LSTM
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, filename='/content/drive/MyDrive/fed_sap_ddos.log', filemode='w',
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Connect to Google Drive
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# Force CPU usage
tf.config.set_visible_devices([], 'GPU')

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# Configure mixed precision
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# Clear memory
def clear_gpu_memory():
    tf.keras.backend.clear_session()
    gc.collect()

# Load and preprocess MNIST data
def load_and_preprocess_data():
    logger.info("Loading and preprocessing MNIST data")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    x_train = x_train.astype('float16')
    y_train = y_train.astype('float16')
    x_test = x_test.astype('float16')
    y_test = y_test.astype('float16')
    num_devices = 60
    data_per_device = len(x_train) // num_devices
    device_data = [(x_train[i*data_per_device:(i+1)*data_per_device],
                    y_train[i*data_per_device:(i+1)*data_per_device]) for i in range(num_devices)]
    return device_data, (x_test, y_test)

# Create CNN model
def create_fl_model():
    model = Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        Conv2D(6, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(12, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(24, activation='relu'),
        Dense(10, activation='softmax', dtype='float32')
    ])
    model.compile(optimizer=tf.keras.optimizers.SGD(),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# Simulate data poisoning
def simulate_poisoning(data, labels, proportion=0.2):
    logger.info("Simulating data poisoning with proportion %.2f", proportion)
    num_samples = int(len(data) * proportion)
    indices = np.random.choice(len(data), num_samples, replace=False)
    poisoned_data = np.copy(data)
    poisoned_labels = np.copy(labels)
    for idx in indices:
        poison_type = random.choice(['corner', 'random_pixels', 'flip'])
        if poison_type == 'corner':
            poisoned_data[idx, :2, :2, 0] = 1.0
        elif poison_type == 'random_pixels':
            x_coords = np.random.randint(0, 28, 5)
            y_coords = np.random.randint(0, 28, 5)
            poisoned_data[idx, x_coords, y_coords, 0] = 1.0
        elif poison_type == 'flip':
            poisoned_data[idx] = 1.0 - poisoned_data[idx]
        true_label = np.argmax(labels[idx])
        if true_label in [5, 7]:
            poisoned_labels[idx] = np.eye(10)[random.randint(0, 9)]
    poisoned_data = np.clip(poisoned_data, 0, 1)
    if np.any(np.isnan(poisoned_data)) or np.any(np.isnan(poisoned_labels)) or \
       np.any(np.isinf(poisoned_data)) or np.any(np.isinf(poisoned_labels)):
        logger.error("Invalid values detected in poisoned data or labels")
        raise ValueError("Invalid values detected in poisoned data or labels")
    return poisoned_data, poisoned_labels

# Load initial input files
def load_initial_input_files(interactions_file, traffic_features_file):
    try:
        interactions = np.loadtxt(interactions_file, delimiter=',')
        traffic_features = []
        with open(traffic_features_file, 'r') as f:
            for line in f:
                features = eval(line.split(': ')[1])
                traffic_features.append(features)
        traffic_features = np.array(traffic_features, dtype=np.float32)
        packet_rates = traffic_features[:, 0]
        num_malicious = np.sum(packet_rates > 100)
        logger.info(f"Initial packet rate stats: min={np.min(packet_rates):.2f}, max={np.max(packet_rates):.2f}, "
                    f"mean={np.mean(packet_rates):.2f}, median={np.median(packet_rates):.2f}")
        logger.info(f"Initial malicious nodes (rate>100): {np.where(packet_rates > 100)[0].tolist()}")
        return interactions, traffic_features
    except Exception as e:
        logger.error(f"Error loading input files: {e}")
        raise ValueError(f"Error loading input files: {e}")

# Generate dynamic traffic features for PPO
def generate_dynamic_traffic_features(num_nodes=60, base_features=None, malicious_indices=None):
    traffic_features = []
    for i in range(num_nodes):
        if base_features is not None:
            base_packet_rate = base_features[i][0]
            base_connections = base_features[i][1]
            base_packet_size = base_features[i][2]
            base_protocol_ratio = base_features[i][3]
        else:
            base_packet_rate = 1.0
            base_connections = 0
            base_packet_size = 50.0
            base_protocol_ratio = 0.5
        if i in malicious_indices:
            packet_rate = random.uniform(100, 1000) if base_features is None else base_packet_rate * random.uniform(0.9, 1.1)
            connections = random.randint(10, 50) if base_features is None else int(base_connections + random.randint(-5, 5))
            avg_packet_size = random.uniform(150, 300) if base_features is None else base_packet_size + random.uniform(-20, 20)
            protocol_ratio = random.uniform(0.9, 1.0) if base_features is None else base_protocol_ratio + random.uniform(-0.1, 0.1)
        else:
            packet_rate = random.uniform(1, 10) if base_features is None else base_packet_rate * random.uniform(0.9, 1.1)
            connections = random.randint(0, 5) if base_features is None else int(base_connections + random.randint(-2, 2))
            avg_packet_size = random.uniform(50, 100) if base_features is None else base_packet_size + random.uniform(-10, 10)
            protocol_ratio = random.uniform(0.5, 0.8) if base_features is None else base_protocol_ratio + random.uniform(-0.05, 0.05)
        packet_rate += random.uniform(-0.01 * packet_rate, 0.01 * packet_rate)
        avg_packet_size += random.uniform(-1, 1)
        protocol_ratio += random.uniform(-0.01, 0.01)
        packet_rate = max(1, round(packet_rate, 2))
        connections = max(0, connections)
        avg_packet_size = max(10, round(avg_packet_size, 2))
        protocol_ratio = max(0, min(1, round(protocol_ratio, 2)))
        features = [packet_rate, connections, avg_packet_size, protocol_ratio]
        traffic_features.append(features)
    traffic_features = np.array(traffic_features, dtype=np.float32)
    logger.info(f"Dynamic malicious nodes (rate>100): {np.where(traffic_features[:, 0] > 100)[0].tolist()}")
    return traffic_features

# Generate dynamic SAP for DDPG
def generate_dynamic_sap(num_nodes=60, base_interactions=None):
    if base_interactions is not None:
        interactions = np.copy(base_interactions)
        num_interactions_per_node = np.sum(base_interactions, axis=1)
        for i in range(num_nodes):
            current_interactions = np.where(interactions[i] == 1)[0]
            num_current = len(current_interactions)
            target_num = int(num_interactions_per_node[i] * random.uniform(0.8, 1.2))
            if target_num > num_current:
                available_nodes = [j for j in range(num_nodes) if j != i and interactions[i, j] == 0]
                if available_nodes:
                    new_interactions = random.sample(available_nodes, min(target_num - num_current, len(available_nodes)))
                    for j in new_interactions:
                        interactions[i, j] = 1
                        interactions[j, i] = 1
            elif target_num < num_current:
                remove_interactions = random.sample(list(current_interactions), num_current - target_num)
                for j in remove_interactions:
                    interactions[i, j] = 0
                    interactions[j, i] = 0
    else:
        interactions = np.zeros((num_nodes, num_nodes), dtype=np.int32)
        for i in range(num_nodes):
            num_interactions = random.randint(5, 20)
            interact_with = random.sample([x for x in range(num_nodes) if x != i], min(num_interactions, num_nodes-1))
            for j in interact_with:
                interactions[i, j] = 1
                interactions[j, i] = 1

    timestamps = []
    for i in range(num_nodes):
        num_interactions = random.randint(5, 15)
        node_timestamps = []
        for _ in range(num_interactions):
            start = random.uniform(0, 60)
            end = start + random.uniform(0.1, 2.0)
            if end <= 60:
                node_timestamps.append((start, end))
        timestamps.append(node_timestamps)

    activity, intimacy = compute_social_attributes(interactions, timestamps)
    return interactions, timestamps, activity, intimacy

# Compute social attributes
def compute_social_attributes(interactions, timestamps):
    num_devices = len(interactions)
    activity = np.sum(interactions, axis=1) / num_devices
    activity = np.array(activity, dtype=np.float16)
    intimacy = np.zeros(num_devices, dtype=np.float16)
    current_time = max([end for device_ts in timestamps for start, end in device_ts], default=1e-6) + 1e-6
    for i in range(num_devices):
        device_timestamps = timestamps[i]
        if not device_timestamps:
            intimacy[i] = 0.1
            logger.info(f"Node {i}: No timestamps, intimacy set to 0.1")
            continue
        begin_times = np.array([start for start, end in device_timestamps])
        end_times = np.array([end for start, end in device_timestamps])
        interaction_times = end_times - begin_times
        t = max(end_times) - min(begin_times) + 1e-6
        avg_interaction_time = np.mean(interaction_times) if len(interaction_times) > 0 else 1e-6
        intimacy_base = avg_interaction_time / t
        decay = np.exp(-(current_time - begin_times) / t)
        new_intimacy = np.sum(decay * (interaction_times / t)) / len(interaction_times) if len(interaction_times) > 0 else 1e-6
        intimacy[i] = (2 / (1 + np.exp(-new_intimacy / intimacy_base)) - 1).astype(np.float16)
        logger.info(f"Node {i}: Intimacy={intimacy[i]:.4f}, Avg interaction time={avg_interaction_time:.4f}")
    return activity, intimacy

# Custom Gym Environment for PPO
class DDoSenv(gym.Env):
    def __init__(self, traffic_features):
        super().__init__()
        self.scaler = StandardScaler()
        self.base_features = self.scaler.fit_transform(traffic_features).astype(np.float32)
        self.num_nodes = len(traffic_features)
        self.current_node = 0
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        self.traffic_features = self.base_features.copy()
        self.randomize_features()
        self.packet_rate_threshold = 100.0
        logger.info(f"Initial PPO threshold: {self.packet_rate_threshold:.2f}")

    def randomize_features(self):
        for i in range(self.num_nodes):
            noise_rate = random.uniform(-0.4, 0.4) * self.base_features[i][0]
            self.traffic_features[i][0] = self.base_features[i][0] + noise_rate
            noise_conn = random.randint(-4, 4)
            self.traffic_features[i][1] = max(0, int(self.base_features[i][1] + noise_conn))
            noise_size = random.uniform(-4, 4)
            self.traffic_features[i][2] = max(0, self.base_features[i][2] + noise_size)
            noise_ratio = random.uniform(-0.4, 0.4)
            self.traffic_features[i][3] = max(0, min(1, self.base_features[i][3] + noise_ratio))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.current_node = 0
        self.randomize_features()
        return self.traffic_features[0].astype(np.float32), {}

    def step(self, action):
        packet_rate = self.scaler.inverse_transform([self.traffic_features[self.current_node]])[0][0]
        connections = self.traffic_features[self.current_node][1]
        true_label = 1 if packet_rate > self.packet_rate_threshold or connections > 10 else 0
        reward = 2.0 if action == true_label and true_label == 1 else 1.0 if action == true_label else -1.5 if action == 1 else -1.0
        self.current_node += 1
        done = self.current_node >= self.num_nodes
        truncated = False
        obs = self.traffic_features[self.current_node % self.num_nodes].astype(np.float32)
        info = {'true_label': true_label, 'node_index': self.current_node - 1}
        return obs, reward, done, truncated, info

    def render(self):
        pass

# DDPG Agent
class DDPGAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = 0.9
        self.tau = 0.01
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        self.actor = self.build_actor()
        self.actor_target = self.build_actor()
        self.actor_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
        self.critic = self.build_critic()
        self.critic_target = self.build_critic()
        self.critic_optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        self.actor_target.set_weights(self.actor.get_weights())
        self.critic_target.set_weights(self.critic.get_weights())

    def build_actor(self):
        model = Sequential([
            tf.keras.layers.Input(shape=(10, self.state_dim)),
            LSTM(16, return_sequences=False),
            Dense(16, activation='relu'),
            Dense(self.action_dim, activation='sigmoid')
        ])
        return model

    def build_critic(self):
        state_input = tf.keras.Input(shape=(10, self.state_dim))
        action_input = tf.keras.Input(shape=(self.action_dim,))
        lstm_out = LSTM(16)(state_input)
        concat = tf.keras.layers.Concatenate()([lstm_out, action_input])
        dense = Dense(16, activation='relu')(concat)
        output = Dense(1)(dense)
        return tf.keras.Model(inputs=[state_input, action_input], outputs=output)

    @tf.function
    def act(self, state):
        state = tf.convert_to_tensor(state, dtype=tf.float16)
        state = tf.expand_dims(state, axis=0)
        action = self.actor(state, training=False)[0]
        noise = tf.random.normal([self.action_dim], 0, 0.01, dtype=tf.float16)
        action = action + noise
        return tf.clip_by_value(action, 0, 1)

    def remember(self, state, action, reward, next_state, done):
        state = state.numpy() if isinstance(state, tf.Tensor) else state
        action = action.numpy() if isinstance(action, tf.Tensor) else action
        next_state = next_state.numpy() if isinstance(next_state, tf.Tensor) else next_state
        self.memory.append((state, action, reward, next_state, done))

    def train(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states = np.array([t[0] for t in batch], dtype=np.float16)
        actions = np.array([t[1] for t in batch], dtype=np.float16)
        rewards = np.array([t[2] for t in batch], dtype=np.float16)
        next_states = np.array([t[3] for t in batch], dtype=np.float16)
        dones = np.array([t[4] for t in batch], dtype=np.float16)

        # Convert all inputs to TensorFlow tensors
        states = tf.convert_to_tensor(states, dtype=tf.float16)
        actions = tf.convert_to_tensor(actions, dtype=tf.float16)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float16)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float16)
        dones = tf.convert_to_tensor(dones, dtype=tf.float16)

        logger.info(f"Training DDPG with state shape: {states.shape}, action shape: {actions.shape}")

        with tf.GradientTape() as tape:
            target_actions = self.actor_target(next_states, training=False)
            target_q = self.critic_target([next_states, target_actions], training=False)
            y = rewards + self.gamma * target_q * (1 - dones)
            q = self.critic([states, actions], training=True)
            critic_loss = tf.reduce_mean(tf.square(y - q))
        critic_grads = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(zip(critic_grads, self.critic.trainable_variables))

        with tf.GradientTape() as tape:
            actions_pred = self.actor(states, training=True)
            q_pred = self.critic([states, actions_pred], training=False)
            actor_loss = -tf.reduce_mean(q_pred)
        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(zip(actor_grads, self.actor.trainable_variables))

        self.soft_update()

    def soft_update(self):
        actor_weights = self.actor.get_weights()
        critic_weights = self.critic.get_weights()
        actor_target_weights = self.actor_target.get_weights()
        critic_target_weights = self.critic_target.get_weights()
        for i in range(len(actor_weights)):
            actor_target_weights[i] = self.tau * actor_weights[i] + (1 - self.tau) * actor_target_weights[i]
        for i in range(len(critic_weights)):
            critic_target_weights[i] = self.tau * critic_weights[i] + (1 - self.tau) * critic_target_weights[i]
        self.actor_target.set_weights(actor_target_weights)
        self.critic_target.set_weights(critic_target_weights)

# Main training loop
def main():
    # Load initial input files
    interactions_file = '/content/drive/MyDrive/interactions.txt'
    traffic_features_file = '/content/drive/MyDrive/traffic_features.txt'
    base_interactions, base_traffic_features = load_initial_input_files(interactions_file, traffic_features_file)

    num_devices = 60
    if base_interactions.shape[0] != num_devices:
        logger.error(f"Expected interactions shape ({num_devices}, {num_devices}), got {base_interactions.shape}")
        raise ValueError(f"Expected interactions shape ({num_devices}, {num_devices}), got {base_interactions.shape}")
    if len(base_traffic_features) != num_devices:
        logger.error(f"Expected traffic_features shape ({num_devices}, 4), got {base_traffic_features.shape}")
        raise ValueError(f"Expected traffic_features shape ({num_devices}, 4), got {base_traffic_features.shape}")

    # Fix malicious indices for all episodes
    num_malicious = int(num_devices * 0.2)
    malicious_indices = random.sample(range(num_devices), num_malicious)
    logger.info(f"Fixed malicious nodes: {malicious_indices}")

    # Load MNIST data
    device_data, (x_test, y_test) = load_and_preprocess_data()

    # Simulate poisoning
    num_poisoned_nodes = int(num_devices * 0.2)
    poisoned_indices = random.sample(range(num_devices), num_poisoned_nodes)
    logger.info(f"Poisoned nodes: {poisoned_indices}")
    for i in poisoned_indices:
        x, y = device_data[i]
        try:
            device_data[i] = simulate_poisoning(x, y)
        except Exception as e:
            logger.error(f"Error poisoning node {i}: {e}")
            raise

    # Initialize DDPG
    state_dim = 6
    action_dim = num_devices
    agent = DDPGAgent(state_dim, action_dim)

    # Initialize models
    global_model = create_fl_model()
    local_model = create_fl_model()

    # Training parameters
    episodes = 100
    fl_iterations = 100
    max_selected_nodes = 8
    ppo_accuracies = []
    fl_accuracies = []
    losses = []
    start_time = time.time()
    prev_selection = np.zeros(num_devices, dtype=np.float16)

    for episode in range(episodes):
        logger.info(f"Starting episode {episode + 1}")
        print(f"Episode {episode + 1}/{episodes}")

        # Generate dynamic traffic features for PPO
        traffic_features = generate_dynamic_traffic_features(num_nodes=num_devices, base_features=base_traffic_features, malicious_indices=malicious_indices)

        # Generate dynamic SAP for DDPG
        interactions, timestamps, activity, intimacy = generate_dynamic_sap(num_nodes=num_devices, base_interactions=base_interactions)

        # Initialize PPO
        env = DDoSenv(traffic_features)
        check_env(env)
        ppo_model = PPO(
            'MlpPolicy',
            env,
            verbose=0,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            learning_rate=0.0001,
            ent_coef=0.01,
            gae_lambda=0.95,
            device='cpu',
            seed=42
        )

        # PPO training
        ppo_model.learn(total_timesteps=500)
        obs, _ = env.reset(seed=42)
        ppo_predictions = []
        true_labels = []
        malicious_nodes = set()
        predicted_malicious = set()
        for i in range(num_devices):
            action, _ = ppo_model.predict(obs, deterministic=True)
            ppo_predictions.append(action)
            obs, reward, done, truncated, info = env.step(action)
            true_labels.append(info['true_label'])
            if i in malicious_indices:
                malicious_nodes.add(info['node_index'])
            if action == 1:
                predicted_malicious.add(info['node_index'])
            if done or truncated:
                break
        ppo_acc = np.mean([1 if p == t else 0 for p, t in zip(ppo_predictions, true_labels)])
        ppo_accuracies.append(ppo_acc)
        logger.info(f"Episode {episode + 1}: PPO Accuracy: {ppo_acc:.4f}, Predicted malicious: {predicted_malicious}, True malicious: {malicious_nodes}")
        print(f"PPO Accuracy: {ppo_acc:.4f}")
        print(f"Predicted Malicious Nodes: {predicted_malicious}")
        print(f"True Malicious Nodes: {malicious_nodes}")

        # DDPG and FL
        state = np.zeros((10, state_dim), dtype=np.float16)
        for t in range(fl_iterations):
            local_losses = []
            valid_indices = [i for i in range(num_devices) if i not in malicious_nodes]
            if not valid_indices:
                logger.warning(f"No valid nodes in episode {episode + 1}, iteration {t + 1}")
                valid_indices = list(range(num_devices))
            clear_gpu_memory()

            for i in valid_indices:
                local_model.set_weights(global_model.get_weights())
                x, y = device_data[i]
                try:
                    logger.info(f"Training node {i}, data shape: {x.shape}, labels shape: {y.shape}")
                    if np.any(np.isnan(x)) or np.any(np.isnan(y)) or np.any(np.isinf(x)) or np.any(np.isinf(y)):
                        logger.error(f"Invalid values detected in data for node {i}")
                        raise ValueError(f"Invalid values detected in data for node {i}")
                    clear_gpu_memory()
                    local_model.fit(x, y, epochs=1, batch_size=32, verbose=0)
                    loss = local_model.evaluate(x, y, batch_size=32, verbose=0)[0]
                    local_losses.append(loss)
                    clear_gpu_memory()
                except Exception as e:
                    logger.error(f"Error training node {i}: {e}")
                    raise

            local_losses_full = np.array([np.inf if i not in valid_indices else local_losses.pop(0) for i in range(num_devices)], dtype=np.float16)
            cpu_usage = np.random.uniform(0.1, 0.8, num_devices).astype(np.float16)

            state[:-1] = state[1:]
            state[-1] = np.array([
                np.mean(activity),
                np.mean(intimacy),
                np.mean(local_losses_full[local_losses_full != np.inf]),
                np.mean(cpu_usage),
                np.mean(prev_selection),
                np.mean(ppo_predictions)
            ], dtype=np.float16)

            assert state.shape == (10, state_dim), f"Expected state shape (10, {state_dim}), got {state.shape}"
            action = agent.act(state).numpy()
            ddpg_action = np.zeros(num_devices, dtype=np.int32)
            for i in valid_indices:
                ddpg_action[i] = 1 if action[i] > 0.5 else 0
            logger.info(f"DDPG selected nodes: {[i for i, sel in enumerate(ddpg_action) if sel == 1]}")

            selected_nodes = [i for i in range(num_devices) if ddpg_action[i] == 1]
            if len(selected_nodes) > max_selected_nodes:
                selected_nodes = random.sample(selected_nodes, max_selected_nodes)
            if len(selected_nodes) < 5 and valid_indices:
                additional_nodes = random.sample(valid_indices, min(5 - len(selected_nodes), len(valid_indices)))
                selected_nodes.extend(additional_nodes)
            logger.info(f"Final selected nodes: {selected_nodes}")

            prev_selection = np.zeros(num_devices, dtype=np.float16)
            for i in selected_nodes:
                prev_selection[i] = 1.0

            if selected_nodes:
                selected_weights = []
                clear_gpu_memory()
                for i in selected_nodes:
                    local_model.set_weights(global_model.get_weights())
                    x, y = device_data[i]
                    try:
                        local_model.fit(x, y, epochs=1, batch_size=32, verbose=0)
                        selected_weights.append(local_model.get_weights())
                        clear_gpu_memory()
                    except Exception as e:
                        logger.error(f"Error training node {i}: {e}")
                        raise
                if selected_weights:
                    new_weights = []
                    for layer in range(len(selected_weights[0])):
                        layer_weights = np.mean([w[layer] for w in selected_weights], axis=0)
                        new_weights.append(layer_weights)
                    global_model.set_weights(new_weights)

            reward = -np.mean([local_losses_full[i] for i in selected_nodes] or [0])
            next_state = state.copy()
            done = (t == fl_iterations - 1)
            agent.remember(state, action, reward, next_state, done)
            if t % 2 == 0:
                agent.train()
                clear_gpu_memory()

        # Evaluate global model
        clear_gpu_memory()
        try:
            loss, accuracy = global_model.evaluate(x_test, y_test, batch_size=32, verbose=0)
            fl_accuracies.append(accuracy)
            losses.append(loss)
        except Exception as e:
            logger.error(f"Error evaluating global model: {e}")
            fl_accuracies.append(0.0)
            losses.append(0.0)

        print(f"Episode {episode + 1}, PPO Accuracy: {ppo_acc:.4f}, FL Accuracy: {fl_accuracies[-1]:.4f}, "
              f"Time: {(time.time() - start_time)/60:.2f} minutes")
        logger.info(f"Episode {episode + 1}: PPO Accuracy: {ppo_acc:.4f}, FL Accuracy: {fl_accuracies[-1]:.4f}, "
                    f"Time: {(time.time() - start_time)/60:.2f}")

    # Save confusion matrix for FL model
    try:
        clear_gpu_memory()
        y_pred = global_model.predict(x_test, batch_size=32, verbose=1)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_test_classes = np.argmax(y_test, axis=1)
        cm = confusion_matrix(y_test_classes, y_pred_classes)
        logger.info(f"Final Confusion Matrix:\n{cm}")
        print(f"Final Confusion Matrix:\n{cm}")
        np.savetxt('/content/drive/MyDrive/confusion_matrix_final.txt', cm, fmt='%d')
    except Exception as e:
        logger.error(f"Error computing confusion matrix: {e}")

    # Save model
    try:
        global_model.save('/content/drive/MyDrive/fed_sap_ddos_model.keras')
    except Exception as e:
        logger.error(f"Error saving final model: {e}")

    # Save results
    np.savetxt('/content/drive/MyDrive/ppo_accuracies.txt', ppo_accuracies)
    np.savetxt('/content/drive/MyDrive/fl_accuracies.txt', fl_accuracies)
    np.savetxt('/content/drive/MyDrive/losses.txt', losses)

    # Plot results
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(ppo_accuracies, label='PPO Accuracy')
    plt.xlabel('Episode')
    plt.ylabel('Accuracy')
    plt.title('PPO Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(fl_accuracies, label='FL Accuracy')
    plt.xlabel('Episode')
    plt.ylabel('Accuracy')
    plt.title('FL Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/training_results.png')
    plt.show()

    final_ppo_acc = np.mean(ppo_accuracies[-3:])
    final_fl_acc = np.mean(fl_accuracies[-3:])
    logger.info(f"Final PPO Accuracy: {final_ppo_acc:.4f}")
    logger.info(f"Final FL Accuracy: {final_fl_acc:.4f}")
    print(f"Final PPO Accuracy: {final_ppo_acc:.4f}")
    print(f"Final FL Accuracy: {final_fl_acc:.4f}")

    clear_gpu_memory()
    return ppo_accuracies, fl_accuracies, losses

if __name__ == '__main__':
    if platform.system() == "Emscripten":
        asyncio.ensure_future(main())
    else:
        ppo_accuracies, fl_accuracies, losses = main()