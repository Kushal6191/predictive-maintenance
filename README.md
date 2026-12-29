# Predictive maintenance alerts for industrial equipment

**[Try the live demo](https://kushalankush-maintenance.streamlit.app/)** (free hosting: if it is asleep, press the wake button and wait about a minute)

**Problem:** Can a model warn that a machine will fail with fewer false alarms than a simple rule?  
**What I built:** Eight alert methods tested on 142 engines kept out of training, with a threshold explorer app.  
**Result:** Fewer false alarms than the best rule (2 against 5), but more missed failures (18 against 7). I would not replace the rule.  
**Data:** Public NASA engine data, produced by a simulator.

![Alert threshold explorer](docs/screenshot.png)

## Results

142 engines were held out whole. Every threshold was chosen on separate validation engines.

| Method | False alerts | Failures caught | Failures missed |
|---|---:|---:|---:|
| My model (gradient boosting on rolling features) | 2 | 124 | 18 |
| Best hand-written rule (composite health index) | 5 | 135 | 7 |

- I wrote down five checks before fitting anything. The model **missed** the main one: 20% fewer false alerts at the same recall.
- Those false alert counts are tiny, so the difference is uncertain (95% interval 0% to 100% fewer).
- All 18 missed failures came from the two harder engine groups, the ones with two fault types.

## How it works

1. Load four NASA C-MAPSS datasets (709 engines) and check their hashes.
2. Split by engine into training, validation and test, so no engine appears twice.
3. Compare four rules with four learned models, using the same scoring: an alert counts if it comes 10 to 50 cycles before failure.
4. Pick thresholds on validation engines only, then score the test engines.

## Run it

```bash
pip install -r requirements.txt -c constraints.txt
python -m pytest -q        # tests, about one minute
python run.py              # rebuild every result, about 10 to 15 minutes

pip install -r requirements-app.txt -c constraints-app.txt
streamlit run app/streamlit_app.py
```

## Limits

The engines are simulated, so this compares methods and does not predict savings in a real fleet. Some extra checks were added after I saw the test results; they are labelled in the report.

**More detail:** [full report](docs/FULL_REPORT.md) · [criteria fixed in advance](docs/PREDECLARATION.md) · [data source and licence status](data/PROVENANCE.md)

Python, scikit-learn, pandas, Streamlit, GitHub Actions. Code under the [MIT licence](LICENSE). Kushal Swaraj Ankush
