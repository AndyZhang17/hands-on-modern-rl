import torch
import torch.nn as nn
import torch.optim as optim 
import random 
import numpy as np

class PolicyNwk(nn.Module):
    def __init__(self):
        super().__init__()
        # 1 input (constant state 1), 2 outputs (prob of A and B)
        self.linear = nn.Linear(1, 2)
        
    def forward(self, x):
        logits = self.linear(x)
        return torch.softmax(logits, dim = -1)
    
# =========
# Constants 
# =========
win_probs = (.3, .7) # A: 30%, B: 70%
lr = 0.01
   


# =====================
# Agent and Environment
# =====================
policy = PolicyNwk()
optimizer = optim.Adam(policy.parameters(), lr=lr)
    
def pull_arm(action): # action: (0, 1)
    return 1.0 if random.random() < win_probs[action] else 0.0

policy_pb_history = []
num_episodes = 300

for ep in range(num_episodes):
    state = torch.tensor([1.0])
    
    # Agent: action, log_prob(action) 
    probs = policy(state)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    
    reward = pull_arm(action.item())
    
    loss = -log_prob * reward
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    with torch.no_grad():
        policy_pb_history.append(policy(state)[1].item()) # P(B)
print(f"Inital p(B): {policy_pb_history[0]:.3f}")
for i in range(0, num_episodes, int(num_episodes/10)):
    print(f"after episode {i+1:4d}: {policy_pb_history[i]:.3f}")
print(f"Final  p(B): {policy_pb_history[-1]:.3f}")