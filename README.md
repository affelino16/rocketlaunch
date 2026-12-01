# RocketLaunch

En AI-agent som lär sig landa en raket i [Gymnasium](https://gymnasium.farama.org/)-miljön
`LunarLander-v3`. Agenten tränas med PPO (Proximal Policy Optimization) från
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

![Den tränade agenten landar mellan flaggorna](assets/lunarlander.gif)

## Resultat

Den medföljande modellen `ppo_lunarlander.zip` får en **medelbelöning på 271,8 ± 13,9** över 10 episoder.
LunarLander räknas som löst vid 200.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Användning

```bash
python main.py watch              # se den tränade agenten landa i ett fönster
python main.py watch --episodes 10
python main.py eval               # mät medelbelöningen (≥ 200 räknas som löst)
python main.py train              # träna (1 000 000 steg som standard) och spara till ppo_lunarlander.zip
python main.py train --timesteps 200000          # kortare träning
python main.py train --show-every 100000         # visa en demo-episod var 100 000:e steg under träningen
```

## Hur det fungerar

- **Miljön:** landaren ser 8 värden (position, hastighet, vinkel och om benen nuddar marken) och väljer ett av 4 alternativ varje steg: ingen motor, vänster motor, huvudmotor eller höger motor. Den får belöning för att landa mjukt mellan flaggorna och straff för att krascha och slösa bränsle.
- **Träningen:** PPO tränar ett litet neuralt nätverk (`MlpPolicy`) med 16 miljöer parallellt och utan rendering, vilket går mycket snabbare. Hyperparametrarna kommer från RL Baselines3 Zoo, där de är inställda för LunarLander.
- **Utvärdering:** `eval` kör agenten deterministiskt i flera episoder och rapporterar medelbelöningen.

## Filer

| Fil | Innehåll |
|---|---|
| `main.py` | Träning, utvärdering och uppspelning (`train`, `eval`, `watch`) |
| `ppo_lunarlander.zip` | Färdigtränad modell |
| `environment.py` | Litet introduktionsexempel: CartPole med slumpmässiga handlingar |
| `assets/lunarlander.gif` | Inspelning av den tränade agenten |
