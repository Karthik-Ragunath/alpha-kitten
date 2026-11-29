# Continual Learning: EWC + Experience Replay

## The Problem: Catastrophic Forgetting

When a neural network learns to beat Opponent A, then trains against Opponent B, it often **forgets** how to beat A. This is catastrophic forgetting -- the new training overwrites the old knowledge.

```
Without continual learning:

  Train vs Random      Train vs Rule-Based    Train vs DREAM
  Win rate vs Random:  Win rate vs Random:    Win rate vs Random:
       90%                  45%                    20%
                        (forgotten!)           (completely gone!)
```

We use two complementary techniques to prevent this:

## EWC (Elastic Weight Consolidation)

### Intuition

Think of your neural network's parameters as a landscape of mountains and valleys. EWC says: **"After learning Task A, figure out which parameters are important for Task A, then put a rubber band on those parameters so they resist changing."**

Parameters that are unimportant for Task A can change freely to learn Task B. Parameters that are critical for Task A are "consolidated" -- held in place by the elastic penalty.

### How It Works

#### Step 1: Train on Task A (Opponent A)

Train normally. After convergence, save the optimal parameters theta_A*.

#### Step 2: Compute Fisher Information Matrix

The Fisher Information Matrix measures **how sensitive the loss is to each parameter**. High Fisher = important parameter.

```
For each training sample (s, a):
    1. Compute log pi(a|s) using current policy
    2. Backpropagate to get gradients
    3. Fisher_i = E[gradient_i^2]  (squared gradients, averaged)
```

**Simple example with 3 parameters:**

```
Parameter   | gradient sample 1 | gradient sample 2 | Fisher (mean of squares)
------------|-------------------|-------------------|------------------------
theta_1     |      0.5          |      0.3          |  (0.25 + 0.09)/2 = 0.17
theta_2     |      2.1          |      1.8          |  (4.41 + 3.24)/2 = 3.83  <-- IMPORTANT!
theta_3     |      0.01         |      0.02         |  (0.0001+0.0004)/2= 0.0003
```

theta_2 has high Fisher = critical for Task A. theta_3 has tiny Fisher = not important.

#### Step 3: Train on Task B with EWC Penalty

```
L_total = L_task_B + lambda * sum_i (F_i * (theta_i - theta_i*)^2)

Where:
  L_task_B        = normal training loss for new opponent
  lambda          = 1000 (penalty strength)
  F_i             = Fisher information for parameter i
  theta_i         = current parameter value
  theta_i*        = optimal value from Task A
```

**For our example:**

```
If theta_2 drifts from 0.5 to 0.8 (change of 0.3):
  penalty_2 = 1000 * 3.83 * (0.3)^2 = 344.7  (HIGH penalty!)

If theta_3 drifts from 0.1 to 0.9 (change of 0.8):
  penalty_3 = 1000 * 0.0003 * (0.8)^2 = 0.19  (tiny penalty, free to change)
```

### Accumulating Across Tasks

When learning Task C after A and B, the Fisher matrices are averaged:

```
F_accumulated = (F_A * 1 + F_B * 1) / 2

This ensures parameters important for ANY previous task are protected.
```

### Architecture

```
                     Normal Training
                          |
                          v
+------------+     +-----------+     +----------+
|  Opponent  | --> | Train     | --> | Compute  |
|  A (done)  |     | policy    |     | Fisher   |
+------------+     +-----------+     | Matrix   |
                                     +----+-----+
                                          |
                    Store: theta_A*, F_A  |
                                          v
+------------+     +-----------+     +----------+
|  Opponent  | --> | Train     | --> | L = L_B  |
|  B (new)   |     | policy    |     | + lambda |
+------------+     +-----------+     | * EWC    |
                                     +----------+
                                          |
                              theta_2 resists changing
                              theta_3 changes freely
```

## Experience Replay

### Intuition

While EWC protects parameters, Experience Replay protects **data**. It keeps a buffer of old experiences and mixes them into current training:

```
Current training batch (100 samples):
  70 samples from current opponent (fresh data)
  30 samples from historical buffer (old opponents)
```

### Reservoir Sampling

The historical buffer has fixed capacity. When it's full, new samples replace old ones with decreasing probability (reservoir sampling), ensuring a representative mix:

```python
def add_sample(sample):
    total_seen += 1
    if buffer_not_full:
        buffer.append(sample)
    else:
        # Replace with probability capacity/total_seen
        idx = random(0, total_seen)
        if idx < capacity:
            buffer[idx] = sample
```

This guarantees each historical sample has equal probability of being in the buffer, regardless of when it was added.

### Architecture

```
+------------------+          +-------------------+
|  Current Buffer  |          | Historical Buffer |
|  (70% of batch)  |          | (30% of batch)    |
|                  |          |                   |
|  opponent_3 data |          | opponent_1 data   |
|  opponent_3 data |          | opponent_2 data   |
|  opponent_3 data |          | opponent_1 data   |
+--------+---------+          +---------+---------+
         |                              |
         +----------+  +---------------+
                    |  |
                    v  v
              Mixed Training Batch
              (fed to agent.update())
```

### The archive_current() Workflow

```
1. Train against Opponent A:
   - add_current(A_data)  -> current buffer fills up

2. Switch to Opponent B:
   - archive_current()    -> A_data moves to historical buffer
   - add_current(B_data)  -> current buffer gets B_data
   - sample(64)           -> 45 from B (current) + 19 from A (historical)

3. Switch to Opponent C:
   - archive_current()    -> B_data merges into historical (reservoir sampling)
   - add_current(C_data)  -> current buffer gets C_data
   - sample(64)           -> 45 from C + 19 from A&B mix
```

## EWC + Replay Together

The two techniques are complementary:

| Technique | What it protects | How |
|-----------|------------------|-----|
| EWC | Network parameters | Penalizes changing important weights |
| Experience Replay | Training data | Mixes old experiences into batches |

Together they provide both **parameter-level** and **data-level** protection against forgetting.

```
With continual learning:

  Train vs Random      Train vs Rule-Based    Train vs DREAM
  Win rate vs Random:  Win rate vs Random:    Win rate vs Random:
       90%                  82%                    75%
                        (mostly preserved!)    (still strong!)
```

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| ewc_lambda | 1000.0 | EWC penalty strength. Higher = more resistance to change |
| capacity | 10000 | Experience replay buffer capacity |
| replay_ratio | 0.3 | Fraction of batch from historical data |

### Tuning ewc_lambda

```
lambda too low  (10):    Forgetting still happens, barely any protection
lambda just right (1000): Good balance -- learns new, retains old
lambda too high (100000): Can't learn new opponents (parameters frozen)
```

## Code Reference

- `src/phase2/continual_learner.py` -- EWC class, ExperienceReplay class
- `src/phase2/league.py` -- League system where continual learning is used
- `tests/test_phase2/test_continual_learning.py` -- Tests for EWC and replay
