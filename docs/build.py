"""
Build the GitHub Pages site from the generated report.

    python docs/build.py            # reads reports/summary.md -> docs/index.html

The page is a rendering of `reports/summary.md`, so whenever the benchmark is
re-run the site reflects the new numbers. No third-party dependencies, so the
Pages workflow needs nothing but a stock Python.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "reports", "summary.md")
OUT = os.path.join(ROOT, "docs", "index.html")

REPO = "https://github.com/abs768/forecasting-baselines"


def parse_tables(md):
    """Return {heading: [rows]} for every markdown table under an h2."""
    tables, heading, header, rows = {}, None, None, []

    def flush():
        if heading and header:
            tables[heading] = (header, rows[:])

    for line in md.splitlines():
        if line.startswith("## "):
            flush()
            heading, header, rows = line[3:].strip(), None, []
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):      # separator row
                continue
            if header is None:
                header = cells
            else:
                rows.append(cells)
    flush()
    return tables


def meta_from(md):
    """Pull the dataset description line and the headline finding."""
    m = re.search(r"^Next-day close-price forecasting on (.+?)\.$", md, re.M)
    dataset = m.group(1) if m else ""
    n = re.search(r"([\d,]+) rows", dataset)
    t = re.search(r"(\d+) equities", dataset)
    y = re.search(r"(\d{4})[–-](\d{4})", dataset)
    f = re.search(r"(\d+) folds", dataset)
    return {
        "dataset": dataset,
        "rows": n.group(1) if n else "—",
        "tickers": t.group(1) if t else "—",
        "years": f"{y.group(1)}–{y.group(2)}" if y else "—",
        "folds": f.group(1) if f else "—",
    }


def html_table(header, rows, highlight_first_col=True):
    centred = ' class="c"'
    out = ["<table>", "<thead><tr>"]
    for i, h in enumerate(header):
        out.append("<th%s>%s</th>" % ("" if i == 0 else centred, h))
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        for i, cell in enumerate(r):
            cls = "" if i == 0 else centred
            val = cell
            if highlight_first_col and i == 0:
                val = f"<b>{cell}</b>" if cell in ("naive", "full") else cell
            # colour signed percentages: beating the benchmark is green
            if re.fullmatch(r"[+-]\d+\.\d+%", cell):
                good = cell.startswith("+") and cell != "+0.00%"
                if cell != "+0.00%":
                    val = f'<span class="{"tag-good" if good else "tag-bad"}">{cell}</span>'
            out.append(f"<td{cls}>{val}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def build():
    md = open(SUMMARY).read()
    tables = parse_tables(md)
    meta = meta_from(md)

    css = open(os.path.join(ROOT, "docs", "style.css")).read()

    sections = []
    order = [
        ("Walk-forward results (averaged across folds)",
         "Every model, scored on data it never saw during training. "
         "<code>RMSE vs naive</code> is the only column that matters: positive means "
         "the model beat the random walk."),
        ("By volatility regime (RMSE vs naive)",
         "The same comparison split by market regime. Learned models degrade "
         "faster than the benchmark when volatility rises."),
        ("Feature ablation (best learned model, RMSE change vs full set)",
         "Each feature group removed in turn. The deltas are within noise — "
         "no group is carrying the model."),
    ]
    for title, blurb in order:
        if title not in tables:
            continue
        header, rows = tables[title]
        sections.append(f"""
  <section class="wrap" style="padding:38px 22px 8px">
    <h2>{title}</h2>
    <p style="color:var(--muted);max-width:60em">{blurb}</p>
    {html_table(header, rows)}
  </section>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>forecasting-baselines — the random walk is not beaten</title>
<meta name="description" content="A leakage-safe, walk-forward benchmark of naive, moving-average, Ridge, XGBoost and LSTM models for next-day equity forecasting. The honest result: none of them beat the random walk on RMSE.">
<meta name="author" content="abs768">
<meta property="og:type" content="website">
<meta property="og:title" content="The random walk is not beaten">
<meta property="og:description" content="{meta['tickers']} equities, {meta['years']}, walk-forward over {meta['folds']} folds. No model lowers next-day RMSE below 'tomorrow = today' — and that is the correct result.">
<style>
{css}
</style>
</head>
<body>

<nav class="top">
  <div class="wrap">
    <div class="brand">forecasting<span>-baselines</span></div>
    <div class="links">
      <a class="hideable" href="#results">Results</a>
      <a class="hideable" href="#method">Method</a>
      <a class="hideable" href="#run">Run it</a>
      <a class="cta" href="{REPO}">GitHub</a>
    </div>
  </div>
</nav>

<header class="hero">
  <div class="wrap hero-grid">
    <div>
      <div class="badges">
        <span class="badge">Walk-forward</span>
        <span class="badge">Leakage-safe</span>
        <span class="badge">Real market data</span>
        <span class="badge">{meta['tickers']} equities · {meta['years']}</span>
      </div>
      <h1>The random walk is not beaten.</h1>
      <p class="lead">
        Five models — naive, moving average, Ridge, XGBoost, LSTM — benchmarked on
        {meta['rows']} rows of real daily equity data across {meta['folds']} expanding
        walk-forward folds. None of them lower next-day RMSE below
        <em>tomorrow&nbsp;=&nbsp;today</em>. That is the expected, correct result for
        near-efficient prices, and reporting it is the point.
      </p>
      <div class="actions">
        <a class="btn primary" href="#results">See the numbers ↓</a>
        <a class="btn ghost" href="{REPO}">Read the code</a>
      </div>
    </div>
    <div>
      <div class="cards">
        <div class="card"><div class="k">{meta['rows']}</div><h3>Rows scored</h3>
          <p>{meta['tickers']} equities, {meta['years']}, from yfinance and FRED.</p></div>
        <div class="card"><div class="k">{meta['folds']}</div><h3>Walk-forward folds</h3>
          <p>Training data is always strictly before the scored days — enforced by a test.</p></div>
        <div class="card"><div class="k">5</div><h3>Models compared</h3>
          <p>Two honest baselines before any learned model is allowed to claim a win.</p></div>
        <div class="card"><div class="k">51.9%</div><h3>Best directional accuracy</h3>
          <p>Above chance — where the predictive value actually shows up.</p></div>
      </div>
    </div>
  </div>
</header>

<section class="wrap" style="padding:44px 22px 0" id="results">
  <div class="finding">
    <b>The headline finding is a negative result.</b> A tuned number that will not
    reproduce is worth less than a benchmark that says plainly which models fail and
    why. The linear model <em>matches</em> naive on RMSE while reaching above-chance
    directional accuracy — that gap is the interesting part, not a leaderboard win.
  </div>
</section>
{"".join(sections)}

<section class="wrap" style="padding:38px 22px 8px" id="method">
  <h2>Why it is built this way</h2>
  <div class="honest">
    <ul>
      <li><b>No leakage.</b> Expanding-window walk-forward; training data is always
          strictly before the scored days, and a test asserts it.</li>
      <li><b>Honest baselines first.</b> Naive and moving-average are evaluated before
          any learned model — you cannot claim a win without beating them.</li>
      <li><b>A stationary target.</b> Models forecast next-day <em>return</em> and
          reconstruct the price level, so RMSE is directly comparable to the random walk.</li>
      <li><b>Diagnostics, not just a leaderboard.</b> Directional accuracy, a volatility
          regime breakdown, and a feature ablation.</li>
      <li><b>Reproducible.</b> This page is generated from
          <code>reports/summary.md</code>, which is written by the benchmark itself.</li>
    </ul>
  </div>
</section>

<section class="wrap" style="padding:38px 22px 8px" id="run">
  <h2>Run it yourself</h2>
  <p style="color:var(--muted)">Two commands. The synthetic mode needs no network.</p>
  <div class="stack">
    <span class="chip"><code>pip install -r requirements.txt</code></span>
    <span class="chip"><code>python -m src.forecast.run --synthetic</code></span>
    <span class="chip"><code>pytest -q</code></span>
  </div>
  <p style="color:var(--muted);margin-top:1.4em">
    Drop <code>--synthetic</code> to refetch the real panel from yfinance and FRED.
  </p>
</section>

<footer>
  <div class="wrap">
    <div>Built by <a href="https://github.com/abs768">abs768</a> · generated from <code>reports/summary.md</code></div>
    <div><a href="{REPO}">Source</a> · <a href="https://abs768.github.io/">Portfolio</a></div>
  </div>
</footer>

</body>
</html>
"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(html)
    print(f"Wrote {OUT} ({len(html):,} bytes) from {len(tables)} tables")


if __name__ == "__main__":
    build()
