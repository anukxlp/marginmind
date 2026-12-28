# MarginMind

**A team of AI agents that turns sales data into pricing and promotion decisions.**

Upload weekly sales and a pricing policy. The agents estimate how customers react to price, work out
which discounts made money, find what is driving profit, and write a decision memo. Every number in
the memo is checked against the evidence before you see it.

<!-- After you deploy, add your link here: **Live demo:** https://YOUR-APP.streamlit.app -->

![The MarginMind decision page](docs/images/app.png)

## What it decides

| Question | Method | Decision |
|---|---|---|
| Should we change this price? | Price elasticity from a log-log regression, then a profit search inside your guardrails | Raise, Cut, Hold or Test first |
| Did our discounts pay back? | Promo weeks compared with a modelled no-promo baseline, plus break-even lift | Keep, Stop or Test first |
| What is driving profit? | Volume, mix, price and cost bridge | Invest, Protect, Fix margin or Review, for each channel |

## How the agents work

```mermaid
flowchart TD
    Q[Business question] --> P[Planner]
    P --> A1[Pricing analyst]
    P --> A2[Promo analyst]
    P --> A3[Growth analyst]
    P --> A4[Research analyst: document search]
    A1 & A2 & A3 & A4 --> C[Compliance]
    C -- documents set a tighter limit --> A1
    C --> S[Strategist]
    S --> R[Critic]
    R -- unsupported claim --> S
    R --> M[Decision memo]
```

Four design choices matter most:

1. **The AI model never does the maths.** It plans, writes and argues. Tested Python code produces
   every number.
2. **Made-up numbers are blocked.** The critic compares each number in the memo with the evidence. A
   memo that fails goes back for up to two rewrites, and then a rule-based memo replaces it.
3. **Documents can tighten the rules, never loosen them.** In the sample, the user allows 10% price
   moves. Compliance finds a 6% limit on page 1 of the policy and sends the work back to pricing.
4. **It can say "I don't know".** If a product's regular price has barely moved, the answer is "Test
   first", not a guess.

The **Ask** tab holds a separate agent for follow-up questions. It picks a tool, reads the result, and
can use up to four tools before it answers.

## Run it on your computer

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The sample analysis starts by itself. No key is needed.

## Put it online

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and choose **Create app**.
3. Pick the repository and set the main file to `app.py`.
4. Open **Advanced settings**, choose Python 3.12, and deploy.

Don't add your own API key to a public app, because every visitor would use your quota. Demo mode needs
no key, and visitors can paste their own.

## Choose an AI model

| Option | Needs | Notes |
|---|---|---|
| Demo mode | Nothing | Same maths. Written rules replace the AI model |
| Gemini | [Key](https://aistudio.google.com/apikey) | Default model: `gemini-3.5-flash` |
| Groq | [Key](https://console.groq.com/keys) | Default model: `openai/gpt-oss-120b` |
| Ollama | [Ollama](https://ollama.com) on the same computer | Default model: `gemma4:12b`. Not available online |

You can change the model name in the sidebar. The question, results and matching document extracts go
to the model you choose. Raw sales rows are never sent.

## Use your own data

Upload a CSV or Excel file with at least 12 weeks of sales. More history gives better answers.

| Column | Needed | Other names accepted |
|---|---|---|
| `week` | Yes | date, order_date, period |
| `product` | Yes | sku, item, product_name |
| `price` | Yes | net_price, selling_price, unit_price |
| `units` | Yes | quantity, qty, units_sold |
| `unit_cost` | Yes | cost, cogs |
| `channel` | No | segment, region |
| `list_price` | No | mrp, regular_price |
| `promo` | No | promotion, on_promo |

## Is the maths right?

The sample company is synthetic, so the true answers are known. That makes the model testable.

| Product | True elasticity | Estimated |
|---|---|---|
| Millet Cookies | -0.70 | -0.86 |
| Trail Mix | -2.00 | -2.02 |
| Herbal Tea | -2.60 | -2.49 |
| Protein Bar | -2.50 | -2.46 |
| Cold-Pressed Juice | -1.80 | Refused: its regular price never moves |

Over 100 freshly generated datasets (400 estimates), the average error was 0.07. The 95% range held the
true value 93% of the time, so the ranges are slightly too narrow. Real data is messier than this and
will give weaker results.

Run the 48 tests with:

```bash
pip install -r requirements-dev.txt
pytest
```

## Limits

- Past prices may have been set in response to demand, which biases elasticity. A price test is the
  reliable check.
- Customers switching between your own products is not modelled, and neither are competitor moves.
- Shoppers who stock up during a promo are not modelled, so promo results may look too good.
- Document search matches words, not meaning. A policy limit written in unusual wording can be missed.
- The number check proves that a figure exists in the evidence. It doesn't prove that the sentence
  around it is fair, so read the memo before acting.

## Project layout

```
app.py                     Streamlit interface
marginmind/data.py         Cleaning and checks
marginmind/analytics.py    Elasticity, price search, promo review, profit bridge
marginmind/rag.py          Document search and policy limits
marginmind/agents.py       LangGraph agent team
marginmind/ask.py          Follow-up agent and its tools
marginmind/grounding.py    Number and citation checks
marginmind/llm.py          Gemini, Groq and Ollama client
marginmind/charts.py       Charts
scripts/make_sample_data.py  Creates the sample company
```

MIT licence. "Pahadi Pantry" is fictional.
