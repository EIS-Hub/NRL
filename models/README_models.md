# NN Models features and initialization

This folder contains the policy network implementations used across teacher training, student distillation, and finetuning. Core files:
- `ANN_models.py`: MLP and RNN (vanilla/GRU/LSTM) policies with optional quantization and input masking.
- `SNN_models.py`: Spiking policies (feedforward and recurrent variants) with encoders/decoders and LIF neurons.
- `PPO_policy.py`, `SAC_policy.py`: SB3-compatible policy wrappers.
Utility files (`utils_*.py`) provide quantization, masking, spike encoding/decoding, and hardware-specific helpers.

All model classes follow a similar API:
- `__init__`: build layers from config (input/output sizes inferred from env; hidden dims, sparsity, quantization, encoder/decoder options).
- `forward(features, ...)`: core computation; for SNNs/RNNs this may accept episode_start flags and manage hidden states.
- `predict(observation, deterministic=True/False)`: convenience to run a policy and postprocess actions (tanh + rescale for continuous).
- `reset_states(...)`: clear recurrent/spiking state between episodes; SNNs also reset membrane currents.
- `inject_RRAM_noise(...)` / `reset_weights()`: optional weight perturbation to simulate NVM noise and then restore originals.

Common hyperparameters (set in student/teacher config files):
- `hidden_size` / `hidden_sizes` (for MLP stacks), `num_layers`
- `quant_input`, `quant_acts`, `quant_taus`, `quant_wrec` (dicts with levels/symmetric/cut/minmax/sd_noise/enable_quant)
- `sparsity` or weight masks 
- `differential_input` / `mask_input_type` (input preprocessing)
- `action_mode` (`continuous`/`discrete`), `log_std_init` (for Gaussian policies)
- `rnn_type` (`rnn`, `gru`, `lstm`) when applicable
- encoder/decoder choices for SNNs (`encoder`, `decoder`, `dt`, `substeps`)

### Hardware-aware features

Quantization helpers (`LinearQuant`, `QNSTE`, `ActivationQuant`) support uniform fake-quant with optional stochastic noise and zero-suppression. Config keys (per-layer or shared) include:
- `levels`: number of quantization levels
- `symmetric`: symmetric vs asymmetric ranges
- `cut`: quantile used to set ranges
- `minmax`: optional explicit bounds
- `sd_noise`: multiplicative Gaussian noise to emulate device variation
- `enable_quant`: gate to turn quant on/off
- `q_suppress`: zero suppression for activations
To enable, pass `quant_input` and `quant_acts` dicts (or lists) in the model config; extraction utilities will broadcast them across layers.

### Input masking

Three state masks are available: `masked_velocity`, `masked_position`, and `None` (no mask). `get_input_mask` consults an environment-specific dictionary to zero out selected indices, so only supported masks per env_id are applied automatically.

### Multi-Layer-Perceptron

Implements feedforward policies for continuous and discrete actions with optional activation/weight quantization, input differencing, and masking. Model-specific knobs: `hidden_sizes`, `bias`, `quant_input`, `quant_acts`, `sparsity/masks`, `differential_input`, `mask_input_type`, `log_std_init`.

### Recurrent Neural Network

Implements vanilla RNN, GRU, or LSTM backbones with a linear readout for actions (and separate head for log-std in SAC/PPO setups). Supports input masking and optional differential inputs; hidden state is managed/reset per episode. Quantization of the recurrent core is not yet supported.

### Spiking Neural Networks

SNN policies include spike encoders (`popsan_population_encoder`, `ratepop_population_encoding`, `diffpop_population_encoder`, or bypass) and decoders (population-rate or PoPSAN-style sums). Computation uses LIF neurons with decay and hard reset:

v_{t+1} = (1 - s_t) * (v_t * exp(-Δt/τ) + I_t) ,  where s_t = 1[ v_t > thr ].

Recurrent variants add synaptic currents and recurrent weights. Quantization supported on weights, activations, and even time constants (`quant_acts`, `quant_taus`, `quant_input`, `quant_wrec`). Actions are produced after aggregating spikes over sub-time-steps and rescaling to env bounds.
