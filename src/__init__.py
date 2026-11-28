"""DQN on CartPole -- experiment package.

Modules
-------
train_common : device selection, autocast, synchronised timing (XPU rules live here)
envs         : Gymnasium CartPole factories (500 / 2000 / unbounded horizons)
networks     : Q network
replay       : experience replay buffer
dqn          : Double DQN agent (target net, Huber loss, grad clipping)
train        : training entry point
evaluate     : greedy evaluation
render       : rollout -> GIF
plot         : figures for the report
"""
