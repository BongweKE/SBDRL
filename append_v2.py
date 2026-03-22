import FuzzyDRL

v2_code = '''

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn.functional as F

class SilverBulletEnv_V2(gym.Env):
    """
    Advanced RL Environment utilizing Differential Sharpe Ratio (DSR) 
    and Discrete DoL Targeting.
    """
    def __init__(self, df: pd.DataFrame, features: list):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.features = features
        self.current_step = 1 # Start at 1 to allow looking back at step-1
        # Leave a 15-minute buffer at the end to validate the 10-point movement
        self.max_steps = len(self.df) - 15 
        
        # Expanded Action Space: Discrete DoL Targets
        # 0: Hold
        # 1: Target 15m BSL | 2: Target 1H BSL | 3: Target 4H/1D BSL
        # 4: Target 15m SSL | 5: Target 1H SSL | 6: Target 4H/1D SSL
        self.action_space = spaces.Discrete(7)
        
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(len(self.features),), dtype=np.float32
        )

        # Differential Sharpe Ratio (DSR) tracking variables
        self.A = 0.0  # Moving average of returns
        self.B = 0.0  # Moving average of squared returns
        self.eta = 0.01  # Adaptation rate for DSR

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 1
        self.A, self.B = 0.0, 0.0
        return self.df.loc[self.current_step, self.features].values.astype(np.float32), {}

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        if done:
            return np.zeros(len(self.features), dtype=np.float32), 0.0, True, False, {}
            
        obs = self.df.loc[self.current_step, self.features].values.astype(np.float32)
        
        # --- 10-Point Minimum Movement Validation ---
        # Look ahead 15 minutes to see if the trade framework validates
        future_window = self.df.loc[self.current_step : self.current_step + 15]
        current_price = self.df.loc[self.current_step, 'Close']
        max_up = future_window['High'].max() - current_price
        max_down = current_price - future_window['Low'].min()

        raw_return = 0.0
        if action in [1, 2, 3]: # Long targeting BSL
            # Reward is positive if it hits the 10-point minimum, otherwise heavily penalized
            raw_return = max_up if max_up >= 10 else -max_down
        elif action in [4, 5, 6]: # Short targeting SSL
            raw_return = max_down if max_down >= 10 else -max_up
        else:
            raw_return = 0.0 # Hold

        # --- Differential Sharpe Ratio Reward Calculation ---
        delta_A = raw_return - self.A
        delta_B = (raw_return ** 2) - self.B
        
        # Variance with a small epsilon to prevent division by zero
        variance = max(self.B - (self.A ** 2), 1e-8) 
        
        # DSR Formula
        dsr = (self.B * delta_A - 0.5 * self.A * delta_B) / (variance ** 1.5)
        
        # Update moving averages for the next step
        self.A += self.eta * delta_A
        self.B += self.eta * delta_B

        # Add info dict for 10-point classification tracking
        info = {
            'raw_return': raw_return, 
            'valid_10pt': abs(raw_return) >= 10 and raw_return > 0
        }
        
        return obs, dsr, done, False, info


def interpret_probabilistic_signals(rppo_agent, a2c_agent, obs, current_price, rppo_lstm_states=None, episode_starts=None):
    """
    Converts network logits into a Softmax Probability Distribution 
    and outputs actionable, human-readable signals.
    """
    target_map = {
        0: "Hold / Wait for Silver Bullet Window",
        1: "Target 15m Buy-Side Liquidity (BSL)",
        2: "Target 1H Buy-Side Liquidity (BSL)",
        3: "Target 4H/Daily Buy-Side Liquidity (BSL)",
        4: "Target 15m Sell-Side Liquidity (SSL)",
        5: "Target 1H Sell-Side Liquidity (SSL)",
        6: "Target 4H/Daily Sell-Side Liquidity (SSL)"
    }

    # Ensure observation is correctly shaped as float32
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

    # Recurrent policies require passing the hidden LSTM states and episode_starts.
    if rppo_lstm_states is None:
        num_layers = rppo_agent.policy.lstm_actor.num_layers
        hidden_size = rppo_agent.policy.lstm_actor.hidden_size
        rppo_lstm_states = (
            torch.zeros(num_layers, 1, hidden_size),
            torch.zeros(num_layers, 1, hidden_size)
        )
        
    if episode_starts is None:
        episode_starts = torch.tensor([[1.0]], dtype=torch.float32)

    # Extract raw logits and apply Softmax
    dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
    probs_rppo = F.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0]
    
    dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
    probs_a2c = F.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]
    
    # Ensemble Soft Voting
    ensemble_probs = (probs_rppo + probs_a2c) / 2.0
    
    best_action = np.argmax(ensemble_probs)
    confidence = ensemble_probs[best_action] * 100

    print(f"\\n--- FDDR Ensemble Signal Output ---")
    print(f"Actionable Signal: {confidence:.2f}% likelihood to {target_map[best_action]}")
    
    print("\\nFull Softmax Probability Distribution:")
    for i, prob in enumerate(ensemble_probs):
        if prob > 0.05: # Only show statistically relevant probabilities
            print(f" - {target_map[i]}: {prob*100:.2f}%")

    # 10-Point Framework Validation Output
    if best_action != 0:
        direction = 1 if best_action in [1, 2, 3] else -1
        target_price = current_price + (10 * direction)
        print(f"\\n[Framework Validation]: S&P 500 Entry at {current_price:.2f}.")
        print(f"Minimum required liquidity exit must be beyond {target_price:.2f} (10+ points).")

    return best_action

def evaluate_classification_target(env, rppo_agent, a2c_agent, eval_steps=1000):
    """
    Evaluates if the ensemble meets the 70% DoL classification accuracy target.
    """
    correct_hits = 0
    total_trades_taken = 0
    
    obs, _ = env.reset()
    
    num_layers = rppo_agent.policy.lstm_actor.num_layers
    hidden_size = rppo_agent.policy.lstm_actor.hidden_size
    rppo_lstm_states = (
        torch.zeros(num_layers, 1, hidden_size),
        torch.zeros(num_layers, 1, hidden_size)
    )
    episode_starts = torch.tensor([[1.0]], dtype=torch.float32)

    for _ in range(eval_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

        dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
        dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
        
        probs = (F.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0] + 
                 F.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]) / 2.0
        
        action = np.argmax(probs)
        obs, reward, done, _, info = env.step(action)
        
        # After first step, episode_starts is False (0.0)
        episode_starts = torch.tensor([[0.0]], dtype=torch.float32)

        if action != 0:
            total_trades_taken += 1
            if info.get('valid_10pt', False):
                correct_hits += 1
                
        if done:
            obs, _ = env.reset()
            episode_starts = torch.tensor([[1.0]], dtype=torch.float32)
            
    accuracy = (correct_hits / total_trades_taken) * 100 if total_trades_taken > 0 else 0
    print(f"\\n--- Evaluation Metrics (Target: >= 70%) ---")
    print(f"Total DoL Targets Nominated: {total_trades_taken}")
    print(f"Successful 10-Point Expansions: {correct_hits}")
    print(f"Classification Accuracy: {accuracy:.2f}%")
    
    return accuracy
'''

with open('FuzzyDRL.py', 'a') as f:
    f.write(v2_code)
