# RocketLaunch

En AI-agent som lär sig landa en raket i [Gymnasium](https://gymnasium.farama.org/)-miljön
`LunarLander-v3`. Agenten tränas med PPO från [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Användning

```bash
python main.py train              # träna (1 000 000 steg som standard) och spara till ppo_lunarlander.zip
python main.py train --timesteps 200000   # kortare träning
python main.py eval               # mät medelbelöningen (≥ 200 räknas som löst)
python main.py watch              # se agenten landa i ett fönster
python main.py watch --episodes 10
```

`enviroment.py` är ett litet introduktionsexempel som kör CartPole med slumpmässiga handlingar.
