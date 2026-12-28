# Career26 Quant Trading Academy: trading bot and tests

This is the code behind my competition journal (simulated market, 14 to 23 December 2026). It has the bot that traded and the tests that produced the figures and tables. The journal explains the reasoning, the changes I made along the way and the results.

I used an AI assistant throughout the project, including to write and debug this code and to run the replays.

## What is here

| Folder | Contents |
|---|---|
| `bot/strategy.py` | The bot of the last day, 23 December, with its three strategies, their stops and the alarms |
| `bot/mock_market.py` | A fake market and a fake clock, to run a whole trading day in seconds without sending any order |
| `analysis/` | The tests behind the journal |
| `analysis/output/` | What each test printed, so the results can be read without the data |

## The three strategies

| Name in the code | Idea |
|---|---|
| S2 | 18 stocks and ETFs tend to come back after moving away from their 30-minute average. The bot bets on the way back, with longs and shorts roughly equal |
| S3 | Options were quoted at 20% to 30% implied volatility while prices moved far more. The bot holds one at-the-money call and one put per stock, and buys a new pair at the current price once the old one has doubled |
| S4 | Four stocks kept jumping back to a stable home level. When one is more than 4% away, the bot buys a cheap option that pays if it returns |

S1, a currency strategy, was dropped on the first day of trading. `analysis/currencies.py` shows why.

## Running the bot on the fake market

```
pip install -r requirements.txt
python3 bot/mock_market.py
python3 bot/mock_market.py --no-jumps     # prices never jump home, so the regime alarm should switch S2 off
python3 bot/mock_market.py --restart      # stops the bot half way and starts it again
```

The prices are made up and the jumps home are built in, so the profit it prints is no evidence that the strategy works. The dry run only checks the code. With `--tape` it replays a recorded day instead.

To trade for real, the bot needs a file called `exchange.py` with eight functions (`get_tape`, `get_account`, `buy`, `sell`, `list_options`, `options_quote`, `buy_option_symbol`, `sell_option_symbol`). In the competition they came from the academy's notebook, which I have left out because it isn't mine.

## Running the tests

The recorded prices are not included, since they come from the academy's simulator. With them, set `COMP_DATA` to a folder with one subfolder per day (`2026-12-17/tape.csv`, `trades.csv`, `equity.csv` and so on) and run any script from `analysis/`. The two scripts with `check_` and `ranges_` in their names take two price files instead. All times in the tests are UK time, and the bot's own clock is Madrid time.

| Question | Scripts |
|---|---|
| Do prices jump back to a fixed level? | `landings.py`, `jump_distances.py`, `snap_threshold.py`, `figure_jumps_home.py`, `home_level_updates.py` |
| Could a random walk look like this? | `random_walk_test.py`, `random_walk_gaps.py` |
| Does it hold on 16 December? | `day_16_dec.py`, `check_16_dec.py`, `ranges_16_dec.py` |
| Were the options cheap? | `realised_vol.py`, `early_exercise.py` |
| Would S2 do better trading towards home? | `s2_home.py`, `s2_home_no_return.py` |
| How do S4's rules and size change its result? | `s4_replay.py`, `s4_by_threshold.py`, `s4_fixed_fraction.py`, `position_sizes.py` |
| Did any currency rule work? | `currencies.py`, `currencies_known_on_17_dec.py`, `currencies_with_16_dec.py`, `currency_correlation.py` |
| What were the results and the largest falls? | `trade_table.py`, `annualised_sharpe.py`, `drawdown_episodes.py`, `drawdown_by_sleeve.py` |

In the jump, random walk, S2 and currency tests, home levels come from earlier days only. The S4 replays and the count of falls use one fixed level per stock, set from 15 to 18 December, so on those first days they are a development result and not a test on new data.
